"""Tabular Foundation Models (TabICLv2, TabPFN-v2) and Neural-TabICL fusion for G2F GxE."""

from __future__ import annotations

import os
from pathlib import Path

# Redirect HuggingFace & TabPFN caches strictly to project root before importing tabicl/tabpfn
_HF_CACHE = str(Path(__file__).resolve().parents[2] / ".hf_cache")
os.environ.setdefault("HF_HOME", _HF_CACHE)
os.environ.setdefault("HUGGINGFACE_HUB_CACHE", str(Path(_HF_CACHE) / "hub"))
os.environ.setdefault("TABPFN_MODEL_CACHE_DIR", str(Path(_HF_CACHE) / "tabpfn"))

import copy
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from torch.utils.data import DataLoader, TensorDataset

from tabicl import TabICLRegressor
from tabpfn import TabPFNRegressor

from src.context_retrieval import MegaEnvDualRetriever, sample_global_context
from src.features import FoldFeatureBuilder, G2FDataStore
from src.metrics import evaluate_predictions
from src.models.neural_encoder import DualBranchGxENet, select_torch_device


def build_compact_tabfm_matrices(
    builder: FoldFeatureBuilder,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    store: G2FDataStore,
    n_g_pcs: int,
    n_env_pcs: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Build compact (~81-dim) fold-safe [G_pcs, has_genotype, Env_pcs] matrices & lookups."""
    tr_envs = sorted(train_df["Env"].astype(str).unique().tolist())
    te_envs = sorted(test_df["Env"].astype(str).unique().tolist())
    all_envs = sorted(set(tr_envs) | set(te_envs))

    X_e_tr_uniq, _, _ = builder._transform_unique_envs(tr_envs, store)
    X_e_all_uniq, _, _ = builder._transform_unique_envs(all_envs, store)

    n_e_comp = min(int(n_env_pcs), max(1, X_e_tr_uniq.shape[0] - 1), X_e_tr_uniq.shape[1])
    e_pca = PCA(n_components=n_e_comp, random_state=int(seed))
    e_pca.fit(X_e_tr_uniq)
    X_e_pcs_all = e_pca.transform(X_e_all_uniq).astype(np.float32)

    env_vec_by_env = {e: X_e_pcs_all[i] for i, e in enumerate(all_envs)}

    tr_hybs = sorted(train_df["Hybrid"].astype(str).unique().tolist())
    te_hybs = sorted(test_df["Hybrid"].astype(str).unique().tolist())
    all_hybs = sorted(set(tr_hybs) | set(te_hybs))

    _, X_g_pcs_all, has_geno_all = builder._transform_unique_hybrids(all_hybs, store)
    g_dim = min(int(n_g_pcs), X_g_pcs_all.shape[1])
    X_g_pcs_sub = X_g_pcs_all[:, :g_dim].astype(np.float32)

    hybrid_vec_by_hybrid = {
        h: X_g_pcs_sub[i] for i, h in enumerate(all_hybs) if has_geno_all[i] > 0.5
    }
    h_idx_map = {h: i for i, h in enumerate(all_hybs)}
    e_idx_map = {e: i for i, e in enumerate(all_envs)}

    def assemble(df: pd.DataFrame) -> np.ndarray:
        row_h = np.array([h_idx_map[h] for h in df["Hybrid"].astype(str)], dtype=np.int64)
        row_e = np.array([e_idx_map[e] for e in df["Env"].astype(str)], dtype=np.int64)
        mat = np.hstack(
            [
                X_g_pcs_sub[row_h],
                has_geno_all[row_h, None],
                X_e_pcs_all[row_e],
            ]
        ).astype(np.float32, copy=False)
        return np.nan_to_num(mat, nan=0.0, posinf=0.0, neginf=0.0)

    return assemble(train_df), assemble(test_df), env_vec_by_env, hybrid_vec_by_hybrid


class TabICLGlobalModel:
    """Ablation: Global stratified context + TabICLv2."""

    name = "tabicl_global"

    def __init__(self, cfg: dict, seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = int(seed)

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        fcfg = self.cfg["features"]
        mcfg = self.cfg["tabicl_global"]
        X_tr, X_te, _, _ = build_compact_tabfm_matrices(
            builder, train_df, test_df, store, fcfg["n_g_pcs"], fcfg["n_env_pcs"], self.seed
        )
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        ctx_idx = sample_global_context(train_df, int(mcfg["max_context"]), seed=self.seed)
        reg = TabICLRegressor(
            n_estimators=int(mcfg["n_estimators"]),
            kv_cache=bool(mcfg["kv_cache"]),
            use_amp=bool(mcfg["use_amp"]),
            device="cpu",
            random_state=self.seed,
            verbose=False,
        )
        reg.fit(X_tr[ctx_idx], y_tr[ctx_idx])
        y_pred = reg.predict(X_te).astype(np.float32)
        return y_pred, {
            "n_features": int(X_tr.shape[1]),
            "context_rows": int(len(ctx_idx)),
            "n_estimators": int(mcfg["n_estimators"]),
        }


class ContextTabICLModel:
    """Mega-Environment Dual-Retrieved Context + TabICLv2."""

    name = "tabicl_context"

    def __init__(self, cfg: dict, seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = int(seed)

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        fcfg = self.cfg["features"]
        rcfg = self.cfg["retrieval"]
        mcfg = self.cfg["tabicl_context"]

        X_tr, X_te, env_vec_by_env, hybrid_vec_by_hybrid = build_compact_tabfm_matrices(
            builder, train_df, test_df, store, fcfg["n_g_pcs"], fcfg["n_env_pcs"], self.seed
        )
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        clusters = MegaEnvDualRetriever.cluster_target_envs(
            test_df, env_vec_by_env, n_mega_envs=int(rcfg["n_mega_envs"]), seed=self.seed
        )
        y_pred = np.empty(len(test_df), dtype=np.float32)
        te_envs_arr = test_df["Env"].astype(str).to_numpy()
        ctx_sizes: list[int] = []

        for cid, envs in clusters.items():
            mask = np.isin(te_envs_arr, envs)
            te_sub_df = test_df.loc[mask]
            ctx_idx = MegaEnvDualRetriever.retrieve_context_indices(
                train_df=train_df,
                test_cluster_df=te_sub_df,
                env_vec_by_env=env_vec_by_env,
                hybrid_vec_by_hybrid=hybrid_vec_by_hybrid,
                max_context=int(mcfg["max_context"]),
                top_k_train_envs=int(rcfg["top_k_train_envs"]),
                global_anchor_frac=float(rcfg["global_anchor_frac"]),
                env_sim_weight=float(rcfg["env_sim_weight"]),
                geno_sim_weight=float(rcfg["geno_sim_weight"]),
                seed=self.seed + cid,
            )
            ctx_sizes.append(int(len(ctx_idx)))
            reg = TabICLRegressor(
                n_estimators=int(mcfg["n_estimators"]),
                kv_cache=bool(mcfg["kv_cache"]),
                use_amp=bool(mcfg["use_amp"]),
                device="cpu",
                random_state=self.seed + cid,
                verbose=False,
            )
            reg.fit(X_tr[ctx_idx], y_tr[ctx_idx])
            y_pred[mask] = reg.predict(X_te[mask]).astype(np.float32)
            print(f"    [tabicl_context] mega_env={cid} ({len(envs)} envs, {mask.sum()} rows, ctx={len(ctx_idx)})", flush=True)

        return y_pred, {
            "n_features": int(X_tr.shape[1]),
            "n_mega_envs": len(clusters),
            "context_sizes": ctx_sizes,
            "n_estimators": int(mcfg["n_estimators"]),
        }


class ContextTabPFNModel:
    """Mega-Environment Dual-Retrieved Context + TabPFN-v2."""

    name = "tabpfn_context"

    def __init__(self, cfg: dict, seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = int(seed)

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        fcfg = self.cfg["features"]
        rcfg = self.cfg["retrieval"]
        mcfg = self.cfg["tabpfn_context"]

        X_tr, X_te, env_vec_by_env, hybrid_vec_by_hybrid = build_compact_tabfm_matrices(
            builder, train_df, test_df, store, fcfg["n_g_pcs"], fcfg["n_env_pcs"], self.seed
        )
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        clusters = MegaEnvDualRetriever.cluster_target_envs(
            test_df, env_vec_by_env, n_mega_envs=int(rcfg["n_mega_envs"]), seed=self.seed
        )
        y_pred = np.empty(len(test_df), dtype=np.float32)
        te_envs_arr = test_df["Env"].astype(str).to_numpy()
        ctx_sizes: list[int] = []

        for cid, envs in clusters.items():
            mask = np.isin(te_envs_arr, envs)
            te_sub_df = test_df.loc[mask]
            ctx_idx = MegaEnvDualRetriever.retrieve_context_indices(
                train_df=train_df,
                test_cluster_df=te_sub_df,
                env_vec_by_env=env_vec_by_env,
                hybrid_vec_by_hybrid=hybrid_vec_by_hybrid,
                max_context=int(mcfg["max_context"]),
                top_k_train_envs=int(rcfg["top_k_train_envs"]),
                global_anchor_frac=float(rcfg["global_anchor_frac"]),
                env_sim_weight=float(rcfg["env_sim_weight"]),
                geno_sim_weight=float(rcfg["geno_sim_weight"]),
                seed=self.seed + cid,
            )
            ctx_sizes.append(int(len(ctx_idx)))
            reg = TabPFNRegressor(
                n_estimators=int(mcfg["n_estimators"]),
                fit_mode=str(mcfg["fit_mode"]),
                ignore_pretraining_limits=True,
                device="cpu",
                random_state=self.seed + cid,
            )
            reg.fit(X_tr[ctx_idx], y_tr[ctx_idx])
            y_pred[mask] = reg.predict(X_te[mask]).astype(np.float32)
            print(f"    [tabpfn_context] mega_env={cid} ({len(envs)} envs, {mask.sum()} rows, ctx={len(ctx_idx)})", flush=True)

        return y_pred, {
            "n_features": int(X_tr.shape[1]),
            "n_mega_envs": len(clusters),
            "context_sizes": ctx_sizes,
            "n_estimators": int(mcfg["n_estimators"]),
        }


class NeuralContextTabICLModel:
    """Dual-Branch GxE Neural Encoder + Mega-Environment Dual-Retrieved TabICLv2."""

    name = "neural_tabicl"

    def __init__(self, cfg: dict, seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = int(seed)

    def _train_and_encode(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, np.ndarray, int]:
        mcfg = self.cfg["neural_tabicl"]
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device, _ = select_torch_device("cpu")

        X_g_tr, X_e_tr = builder.transform_neural(train_df, store)
        X_g_te, X_e_te = builder.transform_neural(test_df, store)
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        itr_mask = ~inner_val_mask
        y_itr = y_tr[itr_mask]
        y_mu = float(y_itr.mean())
        y_sd = max(float(y_itr.std()), 1e-6)
        y_itr_std = ((y_itr - y_mu) / y_sd).astype(np.float32)

        batch_size = int(mcfg["batch_size"])
        max_epochs = int(mcfg["max_epochs"])
        patience = int(mcfg["patience"])
        env_noise_std = float(mcfg["env_noise_std"])

        tr_ds = TensorDataset(
            torch.from_numpy(X_g_tr[itr_mask]),
            torch.from_numpy(X_e_tr[itr_mask]),
            torch.from_numpy(y_itr_std),
        )
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

        net = DualBranchGxENet(
            g_dim=X_g_tr.shape[1],
            e_dim=X_e_tr.shape[1],
            g_hidden=int(mcfg["g_hidden"]),
            e_hidden=int(mcfg["e_hidden"]),
            embed_dim=int(mcfg["embed_dim"]),
            dropout=float(mcfg["dropout"]),
        ).to(device)

        optimizer = torch.optim.AdamW(
            net.parameters(), lr=float(mcfg["lr"]), weight_decay=float(mcfg["weight_decay"])
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        loss_fn = nn.MSELoss()

        ival_df = train_df.loc[inner_val_mask, ["Env", "Yield_Mg_ha"]].copy()
        X_g_ival = X_g_tr[inner_val_mask]
        X_e_ival = X_e_tr[inner_val_mask]

        best_val_rmse = float("inf")
        best_epoch = 0
        best_state = copy.deepcopy(net.state_dict())
        no_improve = 0

        for epoch in range(1, max_epochs + 1):
            net.train()
            for bg, be, by in tr_loader:
                bg = bg.to(device)
                be = be.to(device)
                if env_noise_std > 0.0:
                    be = be + torch.randn_like(be) * env_noise_std
                by = by.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(net(bg, be), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            net.eval()
            val_preds_list = []
            with torch.no_grad():
                for s in range(0, len(X_g_ival), batch_size * 2):
                    e = min(s + batch_size * 2, len(X_g_ival))
                    out = net(
                        torch.from_numpy(X_g_ival[s:e]).to(device),
                        torch.from_numpy(X_e_ival[s:e]).to(device),
                    )
                    val_preds_list.append(out.cpu().numpy())
            val_preds = np.concatenate(val_preds_list) * y_sd + y_mu
            ival_df["y_pred"] = val_preds
            val_sum, _ = evaluate_predictions(ival_df, min_env_n=5)
            val_rmse = float(val_sum["mean_env_rmse"])
            if np.isnan(val_rmse):
                val_rmse = float(val_sum["global_rmse"])

            if val_rmse < best_val_rmse - 1e-4:
                best_val_rmse = val_rmse
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        net.eval()

        def encode_all(xg: np.ndarray, xe: np.ndarray) -> np.ndarray:
            parts = []
            with torch.no_grad():
                for s in range(0, len(xg), batch_size * 2):
                    e = min(s + batch_size * 2, len(xg))
                    z = net.encode(
                        torch.from_numpy(xg[s:e]).to(device),
                        torch.from_numpy(xe[s:e]).to(device),
                    )
                    parts.append(z.cpu().numpy())
            return np.concatenate(parts, axis=0).astype(np.float32)

        return encode_all(X_g_tr, X_e_tr), encode_all(X_g_te, X_e_te), best_epoch

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        fcfg = self.cfg["features"]
        rcfg = self.cfg["retrieval"]
        mcfg = self.cfg["neural_tabicl"]

        z_tr, z_te, best_epoch = self._train_and_encode(
            train_df, test_df, inner_val_mask, builder, store
        )

        # Compress 192-dim learned GxE embeddings strictly on training fold
        z_scaler = StandardScaler()
        z_tr_s = z_scaler.fit_transform(z_tr)
        z_te_s = z_scaler.transform(z_te)
        z_pca = PCA(n_components=int(mcfg["neural_pca_dims"]), random_state=self.seed)
        z_tr_pca = z_pca.fit_transform(z_tr_s).astype(np.float32)
        z_te_pca = z_pca.transform(z_te_s).astype(np.float32)

        # Concatenate with compact G_pcs + has_geno + Env_pcs
        g_dim = int(mcfg["g_pc_dims"])
        e_dim = int(mcfg["e_pc_dims"])
        X_tr_compact, X_te_compact, env_vec_by_env, hybrid_vec_by_hybrid = build_compact_tabfm_matrices(
            builder, train_df, test_df, store, g_dim, e_dim, self.seed
        )

        X_tr_fused = np.hstack([z_tr_pca, X_tr_compact]).astype(np.float32, copy=False)
        X_te_fused = np.hstack([z_te_pca, X_te_compact]).astype(np.float32, copy=False)
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        clusters = MegaEnvDualRetriever.cluster_target_envs(
            test_df, env_vec_by_env, n_mega_envs=int(rcfg["n_mega_envs"]), seed=self.seed
        )
        y_pred = np.empty(len(test_df), dtype=np.float32)
        te_envs_arr = test_df["Env"].astype(str).to_numpy()
        ctx_sizes: list[int] = []

        for cid, envs in clusters.items():
            mask = np.isin(te_envs_arr, envs)
            te_sub_df = test_df.loc[mask]
            ctx_idx = MegaEnvDualRetriever.retrieve_context_indices(
                train_df=train_df,
                test_cluster_df=te_sub_df,
                env_vec_by_env=env_vec_by_env,
                hybrid_vec_by_hybrid=hybrid_vec_by_hybrid,
                max_context=int(mcfg["max_context"]),
                top_k_train_envs=int(rcfg["top_k_train_envs"]),
                global_anchor_frac=float(rcfg["global_anchor_frac"]),
                env_sim_weight=float(rcfg["env_sim_weight"]),
                geno_sim_weight=float(rcfg["geno_sim_weight"]),
                seed=self.seed + cid,
            )
            ctx_sizes.append(int(len(ctx_idx)))
            reg = TabICLRegressor(
                n_estimators=int(mcfg["n_estimators"]),
                kv_cache=bool(mcfg["kv_cache"]),
                use_amp=bool(mcfg["use_amp"]),
                device="cpu",
                random_state=self.seed + cid,
                verbose=False,
            )
            reg.fit(X_tr_fused[ctx_idx], y_tr[ctx_idx])
            y_pred[mask] = reg.predict(X_te_fused[mask]).astype(np.float32)
            print(
                f"    [neural_tabicl] epoch={best_epoch} mega_env={cid} "
                f"({len(envs)} envs, {mask.sum()} rows, ctx={len(ctx_idx)})",
                flush=True,
            )

        return y_pred, {
            "best_encoder_epoch": int(best_epoch),
            "n_features": int(X_tr_fused.shape[1]),
            "n_mega_envs": len(clusters),
            "context_sizes": ctx_sizes,
            "n_estimators": int(mcfg["n_estimators"]),
        }


class OrthoNeuralTabICLModel:
    """Within-Env Orthogonalized Dual-Branch Neural Encoder + Mega-Env Dual-Retrieved TabICLv2."""

    name = "ortho_neural_tabicl"

    def __init__(self, cfg: dict, seed: int = 42) -> None:
        self.cfg = cfg
        self.seed = int(seed)

    def _train_and_encode_within_env(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
        y_c: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray, int, float]:
        mcfg = self.cfg["ortho_neural_tabicl"]
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device, _ = select_torch_device("cpu")

        X_g_tr, X_e_tr = builder.transform_neural(train_df, store)
        X_g_te, X_e_te = builder.transform_neural(test_df, store)

        itr_mask = ~inner_val_mask
        y_itr = y_c[itr_mask]
        y_sd = max(float(y_itr.std()), 1e-6)
        y_itr_std = (y_itr / y_sd).astype(np.float32)

        batch_size = int(mcfg["batch_size"])
        max_epochs = int(mcfg["max_epochs"])
        patience = int(mcfg["patience"])
        env_noise_std = float(mcfg["env_noise_std"])

        tr_ds = TensorDataset(
            torch.from_numpy(X_g_tr[itr_mask]),
            torch.from_numpy(X_e_tr[itr_mask]),
            torch.from_numpy(y_itr_std),
        )
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

        net = DualBranchGxENet(
            g_dim=X_g_tr.shape[1],
            e_dim=X_e_tr.shape[1],
            g_hidden=int(mcfg["g_hidden"]),
            e_hidden=int(mcfg["e_hidden"]),
            embed_dim=int(mcfg["embed_dim"]),
            dropout=float(mcfg["dropout"]),
        ).to(device)

        optimizer = torch.optim.AdamW(
            net.parameters(), lr=float(mcfg["lr"]), weight_decay=float(mcfg["weight_decay"])
        )
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        loss_fn = nn.MSELoss()

        ival_df = train_df.loc[inner_val_mask, ["Env"]].copy()
        ival_df["y_c"] = y_c[inner_val_mask]
        X_g_ival = X_g_tr[inner_val_mask]
        X_e_ival = X_e_tr[inner_val_mask]

        best_val_r = -1e9
        best_epoch = 0
        best_state = copy.deepcopy(net.state_dict())
        no_improve = 0

        for epoch in range(1, max_epochs + 1):
            net.train()
            for bg, be, by in tr_loader:
                bg = bg.to(device)
                be = be.to(device)
                if env_noise_std > 0.0:
                    be = be + torch.randn_like(be) * env_noise_std
                by = by.to(device)
                optimizer.zero_grad(set_to_none=True)
                loss = loss_fn(net(bg, be), by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            net.eval()
            val_preds_list = []
            with torch.no_grad():
                for s in range(0, len(X_g_ival), batch_size * 2):
                    e = min(s + batch_size * 2, len(X_g_ival))
                    out = net(
                        torch.from_numpy(X_g_ival[s:e]).to(device),
                        torch.from_numpy(X_e_ival[s:e]).to(device),
                    )
                    val_preds_list.append(out.cpu().numpy())
            ival_df["y_pred"] = np.concatenate(val_preds_list) * y_sd
            val_sum, _ = evaluate_predictions(ival_df, y_true_col="y_c", min_env_n=5)
            val_r = float(val_sum["mean_env_r"])
            if np.isnan(val_r):
                val_r = -1e9

            if val_r > best_val_r + 1e-4:
                best_val_r = val_r
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in net.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        net.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        net.eval()

        def encode_all(xg: np.ndarray, xe: np.ndarray) -> np.ndarray:
            parts = []
            with torch.no_grad():
                for s in range(0, len(xg), batch_size * 2):
                    e = min(s + batch_size * 2, len(xg))
                    z = net.encode(
                        torch.from_numpy(xg[s:e]).to(device),
                        torch.from_numpy(xe[s:e]).to(device),
                    )
                    parts.append(z.cpu().numpy())
            return np.concatenate(parts, axis=0).astype(np.float32)

        return encode_all(X_g_tr, X_e_tr), encode_all(X_g_te, X_e_te), best_epoch, best_val_r

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        rcfg = self.cfg["retrieval"]
        mcfg = self.cfg["ortho_neural_tabicl"]

        env_means = train_df.groupby("Env")["Yield_Mg_ha"].mean()
        y_c = (train_df["Yield_Mg_ha"] - train_df["Env"].map(env_means)).to_numpy(dtype=np.float32)

        z_tr, z_te, best_epoch, ival_r = self._train_and_encode_within_env(
            train_df, test_df, inner_val_mask, builder, store, y_c
        )

        z_scaler = StandardScaler()
        z_tr_s = z_scaler.fit_transform(z_tr)
        z_te_s = z_scaler.transform(z_te)
        z_pca = PCA(n_components=int(mcfg["neural_pca_dims"]), random_state=self.seed)
        z_tr_pca = z_pca.fit_transform(z_tr_s).astype(np.float32)
        z_te_pca = z_pca.transform(z_te_s).astype(np.float32)

        X_tr_compact, X_te_compact, env_vec_by_env, hybrid_vec_by_hybrid = build_compact_tabfm_matrices(
            builder, train_df, test_df, store, int(mcfg["g_pc_dims"]), int(mcfg["e_pc_dims"]), self.seed
        )
        X_tr_fused = np.hstack([z_tr_pca, X_tr_compact]).astype(np.float32, copy=False)
        X_te_fused = np.hstack([z_te_pca, X_te_compact]).astype(np.float32, copy=False)

        clusters = MegaEnvDualRetriever.cluster_target_envs(
            test_df, env_vec_by_env, n_mega_envs=int(rcfg["n_mega_envs"]), seed=self.seed
        )
        delta_pred = np.empty(len(test_df), dtype=np.float32)
        te_envs_arr = test_df["Env"].astype(str).to_numpy()
        ctx_sizes: list[int] = []

        for cid, envs in clusters.items():
            mask = np.isin(te_envs_arr, envs)
            te_sub_df = test_df.loc[mask]
            ctx_idx = MegaEnvDualRetriever.retrieve_context_indices(
                train_df=train_df,
                test_cluster_df=te_sub_df,
                env_vec_by_env=env_vec_by_env,
                hybrid_vec_by_hybrid=hybrid_vec_by_hybrid,
                max_context=int(mcfg["max_context"]),
                top_k_train_envs=int(rcfg["top_k_train_envs"]),
                global_anchor_frac=float(rcfg["global_anchor_frac"]),
                env_sim_weight=float(rcfg["env_sim_weight"]),
                geno_sim_weight=float(rcfg["geno_sim_weight"]),
                seed=self.seed + cid,
            )
            ctx_sizes.append(int(len(ctx_idx)))
            reg = TabICLRegressor(
                n_estimators=int(mcfg["n_estimators"]),
                kv_cache=bool(mcfg["kv_cache"]),
                use_amp=bool(mcfg["use_amp"]),
                device="cpu",
                random_state=self.seed + cid,
                verbose=False,
            )
            reg.fit(X_tr_fused[ctx_idx], y_c[ctx_idx])
            delta_pred[mask] = reg.predict(X_te_fused[mask]).astype(np.float32)
            print(
                f"    [ortho_neural_tabicl] ep={best_epoch} (ival_r={ival_r:.3f}) mega_env={cid} "
                f"({len(envs)} envs, {mask.sum()} rows, ctx={len(ctx_idx)})",
                flush=True,
            )

        # Strictly zero-center within each test Env for pure genetic+GxE ranking
        delta_series = pd.Series(delta_pred)
        delta_zero = (
            delta_series - delta_series.groupby(test_df["Env"].astype(str).to_numpy()).transform("mean")
        ).to_numpy(dtype=np.float32)

        return delta_zero, {
            "best_encoder_epoch": int(best_epoch),
            "ival_within_env_r": round(ival_r, 4),
            "n_features": int(X_tr_fused.shape[1]),
            "n_mega_envs": len(clusters),
            "context_sizes": ctx_sizes,
            "n_estimators": int(mcfg["n_estimators"]),
        }
