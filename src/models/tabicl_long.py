"""Long-Context TabICLv2 architectures (Full-Cohort Raw, Two-Stage Orthogonalized, Multimodal 1D-CNN)."""

from __future__ import annotations

import gc
import os
from pathlib import Path

os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

import numpy as np
import pandas as pd
import torch
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
from tabicl import TabICLRegressor

from src.context_retrieval import (
    MegaEnvDualRetriever,
    retrieve_climate_cluster_indices,
    sample_global_context,
    sample_global_context_nested,
)
from src.features import FoldFeatureBuilder, G2FDataStore
from src.models.multimodal_encoder import (
    DailyWeatherTensorBuilder,
    train_multimodal_within_env_encoder,
)

DEFAULT_ALPHAS = [0.025, 0.05, 0.10, 0.50, 0.90, 0.95, 0.975]


def quantile_col_names(alphas: list[float]) -> list[str]:
    return [f"q_{int(round(float(a) * 1000)):04d}" for a in alphas]


def resolve_device_and_amp(use_amp_cfg: bool) -> tuple[str, bool]:
    if torch.cuda.is_available():
        return "cuda", bool(use_amp_cfg)
    return "cpu", False


def build_inference_config(tcfg: dict) -> dict | None:
    max_pinned = tcfg.get("max_pinned_memory_mb")
    disk_dir = tcfg.get("disk_offload_dir")
    col_cfg: dict[str, object] = {}
    if max_pinned is not None:
        col_cfg["max_pinned_memory_mb"] = float(max_pinned)
    if disk_dir:
        Path(str(disk_dir)).mkdir(parents=True, exist_ok=True)
        col_cfg["disk_offload_dir"] = str(disk_dir)
    return {"COL_CONFIG": col_cfg} if col_cfg else None


def predict_tabicl_full(
    reg: TabICLRegressor,
    X_te: np.ndarray,
    alphas: list[float],
    chunk_size: int = 4096,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Predict mean, variance, and quantiles in chunks to keep GPU VRAM bounded."""
    n = len(X_te)
    means: list[np.ndarray] = []
    variances: list[np.ndarray] = []
    quants: list[np.ndarray] = []

    for start in range(0, n, int(chunk_size)):
        end = min(start + int(chunk_size), n)
        out = reg.predict(
            X_te[start:end],
            output_type=["mean", "variance", "quantiles"],
            alphas=alphas,
        )
        m = np.asarray(out["mean"], dtype=np.float32).ravel()
        v = np.maximum(np.asarray(out["variance"], dtype=np.float32).ravel(), 1e-6)
        q = np.asarray(out["quantiles"], dtype=np.float32)
        q = np.maximum.accumulate(q, axis=1)
        means.append(m)
        variances.append(v)
        quants.append(q)

    return (
        np.concatenate(means, axis=0),
        np.concatenate(variances, axis=0),
        np.concatenate(quants, axis=0),
    )


def _subsample_if_requested(
    train_df: pd.DataFrame,
    max_context: int,
    seed: int,
    sampling_mode: str = "stratified",
) -> np.ndarray:
    n_tr = len(train_df)
    if max_context <= 0 or n_tr <= max_context:
        return np.arange(n_tr, dtype=np.int64)
    if sampling_mode == "nested_stratified":
        return sample_global_context_nested(train_df, int(max_context), seed=seed)
    return sample_global_context(train_df, int(max_context), seed=seed)


def _fit_or_load_stage1_env(
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    builder: FoldFeatureBuilder,
    store: G2FDataStore,
    tcfg: dict,
    alphas: list[float],
    device: str,
    use_amp: bool,
    chunk_sz: int,
    seed: int,
    fold_cache_dir: Path | None,
    fold_cache_key: str | None,
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray, np.ndarray, list[str], list[str]]:
    """Run or load cached Stage-1 Macro-Environment TabICLv2 predictions plus Env covariate matrices."""
    uniq_e_tr = sorted(train_df["Env"].astype(str).unique().tolist())
    uniq_e_te = sorted(test_df["Env"].astype(str).unique().tolist())
    X_e_tr, _, _ = builder._transform_unique_envs(uniq_e_tr, store)
    X_e_te, _, _ = builder._transform_unique_envs(uniq_e_te, store)

    cache_p = (
        Path(fold_cache_dir) / f"stage1_{fold_cache_key}.npz"
        if (fold_cache_dir is not None and fold_cache_key)
        else None
    )
    if cache_p is not None and cache_p.exists():
        dat = np.load(cache_p, allow_pickle=False)
        return (
            dat["mu_e_te"].astype(np.float32),
            dat["var_e_te"].astype(np.float32),
            int(dat["stage1_envs"][0]),
            X_e_tr,
            X_e_te,
            uniq_e_tr,
            uniq_e_te,
        )

    env_means = train_df.groupby("Env")["Yield_Mg_ha"].mean()
    y_e_tr = np.array([float(env_means[e]) for e in uniq_e_tr], dtype=np.float32)

    reg_env = TabICLRegressor(
        n_estimators=int(tcfg.get("stage1_env_n_estimators", 16)),
        kv_cache=False,
        use_amp=use_amp,
        use_fa3=bool(tcfg.get("use_fa3", False)),
        device=device,
        random_state=seed,
        verbose=False,
    )
    reg_env.fit(X_e_tr, y_e_tr)
    mu_e_u, var_e_u, _ = predict_tabicl_full(reg_env, X_e_te, alphas=alphas, chunk_size=chunk_sz)

    mu_map = dict(zip(uniq_e_te, mu_e_u.tolist()))
    var_map = dict(zip(uniq_e_te, var_e_u.tolist()))
    te_env_s = test_df["Env"].astype(str)
    mu_e_te = te_env_s.map(mu_map).to_numpy(dtype=np.float32)
    var_e_te = te_env_s.map(var_map).to_numpy(dtype=np.float32)

    del reg_env
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    if cache_p is not None:
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        np.savez(
            cache_p,
            mu_e_te=mu_e_te,
            var_e_te=var_e_te,
            stage1_envs=np.array([len(uniq_e_tr)], dtype=np.int64),
        )

    return mu_e_te, var_e_te, int(len(uniq_e_tr)), X_e_tr, X_e_te, uniq_e_tr, uniq_e_te


def _fit_predict_stage2_tabicl(
    X_tr: np.ndarray,
    y_tr: np.ndarray,
    X_te: np.ndarray,
    train_df: pd.DataFrame,
    test_df: pd.DataFrame,
    max_context: int,
    sampling_mode: str,
    n_retrieval_clusters: int,
    env_vec_by_env: dict[str, np.ndarray] | None,
    tcfg: dict,
    inf_cfg: dict | None,
    alphas: list[float],
    device: str,
    use_amp: bool,
    chunk_sz: int,
    seed: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Fit & predict Stage-2 (or full raw) TabICLv2 via stratified, nested, or climate-retrieval context."""
    n_tr = len(train_df)
    if sampling_mode == "climate_retrieval" and 0 < max_context < n_tr:
        if env_vec_by_env is None:
            raise ValueError("env_vec_by_env is required for climate_retrieval mode.")
        clusters = MegaEnvDualRetriever.cluster_target_envs(
            test_df, env_vec_by_env, n_mega_envs=int(n_retrieval_clusters), seed=seed
        )
        te_envs_arr = test_df["Env"].astype(str).to_numpy()
        n_te = len(test_df)
        p_mean = np.empty(n_te, dtype=np.float32)
        p_var = np.empty(n_te, dtype=np.float32)
        p_q = np.empty((n_te, len(alphas)), dtype=np.float32)
        ctx_counts: list[int] = []
        for cid, cl_envs in clusters.items():
            mask = np.isin(te_envs_arr, cl_envs)
            ctx_idx = retrieve_climate_cluster_indices(
                train_df, cl_envs, env_vec_by_env, int(max_context), seed=seed + cid
            )
            ctx_counts.append(int(len(ctx_idx)))
            reg = TabICLRegressor(
                n_estimators=int(tcfg["n_estimators"]),
                batch_size=int(tcfg["batch_size"]),
                kv_cache=bool(tcfg["kv_cache"]),
                use_amp=use_amp,
                use_fa3=bool(tcfg.get("use_fa3", False)),
                offload_mode=str(tcfg.get("offload_mode", "auto")),
                disk_offload_dir=tcfg.get("disk_offload_dir"),
                inference_config=inf_cfg,
                device=device,
                random_state=seed + cid,
                verbose=False,
            )
            reg.fit(X_tr[ctx_idx], y_tr[ctx_idx])
            m_c, v_c, q_c = predict_tabicl_full(reg, X_te[mask], alphas=alphas, chunk_size=chunk_sz)
            p_mean[mask] = m_c
            p_var[mask] = v_c
            p_q[mask] = q_c
            del reg
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        return p_mean, p_var, p_q, int(round(float(np.mean(ctx_counts))))

    ctx_idx = _subsample_if_requested(train_df, max_context, seed, sampling_mode=sampling_mode)
    reg = TabICLRegressor(
        n_estimators=int(tcfg["n_estimators"]),
        batch_size=int(tcfg["batch_size"]),
        kv_cache=bool(tcfg["kv_cache"]),
        use_amp=use_amp,
        use_fa3=bool(tcfg.get("use_fa3", False)),
        offload_mode=str(tcfg.get("offload_mode", "auto")),
        disk_offload_dir=tcfg.get("disk_offload_dir"),
        inference_config=inf_cfg,
        device=device,
        random_state=seed,
        verbose=False,
    )
    reg.fit(X_tr[ctx_idx], y_tr[ctx_idx])
    p_mean, p_var, p_q = predict_tabicl_full(reg, X_te, alphas=alphas, chunk_size=chunk_sz)
    del reg
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return p_mean, p_var, p_q, int(len(ctx_idx))


class TabICLFullRawModel:
    """Full-cohort long-context TabICLv2 on explicit ~191-dim G+E tabular features."""

    name = "tabicl_full_raw"

    def __init__(
        self,
        cfg: dict,
        seed: int = 42,
        max_context: int = -1,
        sampling_mode: str = "stratified",
        n_retrieval_clusters: int = 6,
        fold_cache_dir: Path | None = None,
        fold_cache_key: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.max_context = int(max_context)
        self.sampling_mode = str(sampling_mode)
        self.n_retrieval_clusters = int(n_retrieval_clusters)
        self.fold_cache_dir = fold_cache_dir
        self.fold_cache_key = fold_cache_key

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
        wx_builder: DailyWeatherTensorBuilder | None = None,
    ) -> dict:
        tcfg = self.cfg["tabicl_long"]
        alphas = [float(a) for a in tcfg.get("quantile_alphas", DEFAULT_ALPHAS)]
        device, use_amp = resolve_device_and_amp(bool(tcfg.get("use_amp", True)))
        inf_cfg = build_inference_config(tcfg)

        X_tr, feat_names = builder.transform_tabular(train_df, store)
        X_te, _ = builder.transform_tabular(test_df, store)
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        env_vec_by_env = None
        if self.sampling_mode == "climate_retrieval":
            uniq_e_tr = sorted(train_df["Env"].astype(str).unique().tolist())
            uniq_e_te = sorted(test_df["Env"].astype(str).unique().tolist())
            X_e_tr, _, _ = builder._transform_unique_envs(uniq_e_tr, store)
            X_e_te, _, _ = builder._transform_unique_envs(uniq_e_te, store)
            env_vec_by_env = {e: v for e, v in zip(uniq_e_tr, X_e_tr)}
            env_vec_by_env.update({e: v for e, v in zip(uniq_e_te, X_e_te)})

        y_pred, y_var, y_q, ctx_rows = _fit_predict_stage2_tabicl(
            X_tr=X_tr,
            y_tr=y_tr,
            X_te=X_te,
            train_df=train_df,
            test_df=test_df,
            max_context=self.max_context,
            sampling_mode=self.sampling_mode,
            n_retrieval_clusters=self.n_retrieval_clusters,
            env_vec_by_env=env_vec_by_env,
            tcfg=tcfg,
            inf_cfg=inf_cfg,
            alphas=alphas,
            device=device,
            use_amp=use_amp,
            chunk_sz=int(tcfg.get("predict_chunk_size", 100000)),
            seed=self.seed,
        )

        return {
            "y_pred": y_pred,
            "y_var": y_var,
            "quantiles": y_q,
            "alphas": alphas,
            "extra_cols": {},
            "info": {
                "device": device,
                "use_amp": use_amp,
                "sampling_mode": self.sampling_mode,
                "n_features": int(len(feat_names)),
                "context_rows": int(ctx_rows),
                "total_train_rows": int(len(train_df)),
                "n_estimators": int(tcfg["n_estimators"]),
            },
        }


class TabICLTwoStageOrthoModel:
    """Pure 2-Stage Orthogonalized Long-Context TabICLv2 (Macro-Env FM + Micro-GxE FM)."""

    name = "tabicl_twostage_ortho"

    def __init__(
        self,
        cfg: dict,
        seed: int = 42,
        max_context: int = -1,
        sampling_mode: str = "stratified",
        n_retrieval_clusters: int = 6,
        fold_cache_dir: Path | None = None,
        fold_cache_key: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.max_context = int(max_context)
        self.sampling_mode = str(sampling_mode)
        self.n_retrieval_clusters = int(n_retrieval_clusters)
        self.fold_cache_dir = fold_cache_dir
        self.fold_cache_key = fold_cache_key

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
        wx_builder: DailyWeatherTensorBuilder | None = None,
    ) -> dict:
        tcfg = self.cfg["tabicl_long"]
        alphas = [float(a) for a in tcfg.get("quantile_alphas", DEFAULT_ALPHAS)]
        device, use_amp = resolve_device_and_amp(bool(tcfg.get("use_amp", True)))
        chunk_sz = int(tcfg.get("predict_chunk_size", 100000))
        inf_cfg = build_inference_config(tcfg)

        mu_e_te, var_e_te, n_s1_envs, X_e_tr, X_e_te, uniq_e_tr, uniq_e_te = _fit_or_load_stage1_env(
            train_df,
            test_df,
            builder,
            store,
            tcfg,
            alphas,
            device,
            use_amp,
            chunk_sz,
            self.seed,
            self.fold_cache_dir,
            self.fold_cache_key,
        )
        env_vec_by_env = {e: v for e, v in zip(uniq_e_tr, X_e_tr)}
        env_vec_by_env.update({e: v for e, v in zip(uniq_e_te, X_e_te)})

        # --- Stage 2: Within-Env GxE TabICLv2 ---
        env_means = train_df.groupby("Env")["Yield_Mg_ha"].mean()
        y_c = (train_df["Yield_Mg_ha"] - train_df["Env"].map(env_means)).to_numpy(dtype=np.float32)
        X_tr_tab, feat_names = builder.transform_tabular(train_df, store)
        X_te_tab, _ = builder.transform_tabular(test_df, store)

        delta_mean, delta_var, delta_q, ctx_rows = _fit_predict_stage2_tabicl(
            X_tr=X_tr_tab,
            y_tr=y_c,
            X_te=X_te_tab,
            train_df=train_df,
            test_df=test_df,
            max_context=self.max_context,
            sampling_mode=self.sampling_mode,
            n_retrieval_clusters=self.n_retrieval_clusters,
            env_vec_by_env=env_vec_by_env,
            tcfg=tcfg,
            inf_cfg=inf_cfg,
            alphas=alphas,
            device=device,
            use_amp=use_amp,
            chunk_sz=chunk_sz,
            seed=self.seed + 7,
        )

        # Zero-center micro predictions within each test Env for pure G+GxE ranking
        te_env_s = test_df["Env"].astype(str)
        env_offset = (
            pd.Series(delta_mean).groupby(te_env_s.to_numpy()).transform("mean").to_numpy(dtype=np.float32)
        )
        delta_zero = (delta_mean - env_offset).astype(np.float32)
        delta_q_zero = (delta_q - env_offset[:, None]).astype(np.float32)

        y_pred = (mu_e_te + delta_zero).astype(np.float32)
        y_var = np.maximum(var_e_te + delta_var, 1e-6).astype(np.float32)
        scale = np.sqrt(y_var / np.maximum(delta_var, 1e-6))[:, None]
        y_q = (y_pred[:, None] + (delta_q_zero - delta_zero[:, None]) * scale).astype(np.float32)
        y_q = np.maximum.accumulate(y_q, axis=1)

        return {
            "y_pred": y_pred,
            "y_var": y_var,
            "quantiles": y_q,
            "alphas": alphas,
            "extra_cols": {
                "mu_env_tabicl": mu_e_te,
                "var_env_tabicl": var_e_te,
                "delta_tabicl": delta_zero,
                "var_gxe_tabicl": delta_var,
            },
            "info": {
                "device": device,
                "use_amp": use_amp,
                "sampling_mode": self.sampling_mode,
                "n_features": int(len(feat_names)),
                "stage1_envs": int(n_s1_envs),
                "context_rows": int(ctx_rows),
                "total_train_rows": int(len(train_df)),
                "n_estimators": int(tcfg["n_estimators"]),
            },
        }


class TabICLMultimodalOrthoModel:
    """Two-Stage Orthogonalized Long-Context TabICLv2 + Daily-Weather 1D-CNN Multimodal Embeddings."""

    name = "tabicl_multimodal_ortho"

    def __init__(
        self,
        cfg: dict,
        seed: int = 42,
        max_context: int = -1,
        sampling_mode: str = "stratified",
        n_retrieval_clusters: int = 6,
        fold_cache_dir: Path | None = None,
        fold_cache_key: str | None = None,
    ) -> None:
        self.cfg = cfg
        self.seed = int(seed)
        self.max_context = int(max_context)
        self.sampling_mode = str(sampling_mode)
        self.n_retrieval_clusters = int(n_retrieval_clusters)
        self.fold_cache_dir = fold_cache_dir
        self.fold_cache_key = fold_cache_key

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
        wx_builder: DailyWeatherTensorBuilder,
    ) -> dict:
        tcfg = self.cfg["tabicl_long"]
        mcfg = self.cfg["multimodal_encoder"]
        alphas = [float(a) for a in tcfg.get("quantile_alphas", DEFAULT_ALPHAS)]
        device, use_amp = resolve_device_and_amp(bool(tcfg.get("use_amp", True)))
        chunk_sz = int(tcfg.get("predict_chunk_size", 100000))
        inf_cfg = build_inference_config(tcfg)

        mu_e_te, var_e_te, n_s1_envs, X_e_tr, X_e_te, uniq_e_tr, uniq_e_te = _fit_or_load_stage1_env(
            train_df,
            test_df,
            builder,
            store,
            tcfg,
            alphas,
            device,
            use_amp,
            chunk_sz,
            self.seed,
            self.fold_cache_dir,
            self.fold_cache_key,
        )
        env_vec_by_env = {e: v for e, v in zip(uniq_e_tr, X_e_tr)}
        env_vec_by_env.update({e: v for e, v in zip(uniq_e_te, X_e_te)})

        # --- Stage 2A: Multimodal 1D-CNN + Residual MLP Within-Env Encoder (with optional fold cache) ---
        env_means = train_df.groupby("Env")["Yield_Mg_ha"].mean()
        y_c = (train_df["Yield_Mg_ha"] - train_df["Env"].map(env_means)).to_numpy(dtype=np.float32)
        te_env_s = test_df["Env"].astype(str)

        s2a_cache = (
            Path(self.fold_cache_dir) / f"stage2a_{self.fold_cache_key}.npz"
            if (self.fold_cache_dir is not None and self.fold_cache_key)
            else None
        )
        if s2a_cache is not None and s2a_cache.exists():
            cdat = np.load(s2a_cache, allow_pickle=False)
            z_tr_pca = cdat["z_tr_pca"].astype(np.float32)
            z_te_pca = cdat["z_te_pca"].astype(np.float32)
            best_ep = int(cdat["best_ep"][0])
            ival_r = float(cdat["ival_r"][0])
            enc_dev = str(cdat["enc_dev"][0])
        else:
            wx_builder.fit(uniq_e_tr)
            wx_seq_tr_u = wx_builder.transform(uniq_e_tr)
            wx_seq_te_u = wx_builder.transform(uniq_e_te)

            tr_e_map = {e: i for i, e in enumerate(uniq_e_tr)}
            te_e_map = {e: i for i, e in enumerate(uniq_e_te)}
            row_e_tr_idx = np.array([tr_e_map[e] for e in train_df["Env"].astype(str)], dtype=np.int64)
            row_e_te_idx = np.array([te_e_map[e] for e in te_env_s], dtype=np.int64)

            X_g_tr_nn, X_es_tr_nn = builder.transform_neural(train_df, store)
            X_g_te_nn, X_es_te_nn = builder.transform_neural(test_df, store)

            z_tr, z_te, best_ep, ival_r, enc_dev = train_multimodal_within_env_encoder(
                X_g_tr=X_g_tr_nn,
                X_e_static_tr=X_es_tr_nn,
                wx_seq_tr_unique=wx_seq_tr_u,
                row_e_tr_idx=row_e_tr_idx,
                y_c_tr=y_c,
                inner_val_mask=inner_val_mask,
                tr_envs_series=train_df["Env"],
                X_g_te=X_g_te_nn,
                X_e_static_te=X_es_te_nn,
                wx_seq_te_unique=wx_seq_te_u,
                row_e_te_idx=row_e_te_idx,
                mcfg=mcfg,
                seed=self.seed,
            )
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

            z_scaler = StandardScaler()
            z_tr_s = z_scaler.fit_transform(z_tr)
            z_te_s = z_scaler.transform(z_te)
            n_z_comp = min(int(mcfg["neural_pca_dims"]), z_tr_s.shape[0] - 1, z_tr_s.shape[1])
            z_pca = PCA(n_components=n_z_comp, random_state=self.seed)
            z_tr_pca = z_pca.fit_transform(z_tr_s).astype(np.float32)
            z_te_pca = z_pca.transform(z_te_s).astype(np.float32)

            if s2a_cache is not None:
                s2a_cache.parent.mkdir(parents=True, exist_ok=True)
                np.savez(
                    s2a_cache,
                    z_tr_pca=z_tr_pca,
                    z_te_pca=z_te_pca,
                    best_ep=np.array([best_ep], dtype=np.int64),
                    ival_r=np.array([ival_r], dtype=np.float64),
                    enc_dev=np.array([enc_dev]),
                )

        # --- Stage 2B: Within-Env Long-Context TabICLv2 on [z_mm_pca, X_tab] ---
        X_tr_tab, _ = builder.transform_tabular(train_df, store)
        X_te_tab, _ = builder.transform_tabular(test_df, store)
        X_tr_fused = np.hstack([z_tr_pca, X_tr_tab]).astype(np.float32, copy=False)
        X_te_fused = np.hstack([z_te_pca, X_te_tab]).astype(np.float32, copy=False)

        delta_mean, delta_var, delta_q, ctx_rows = _fit_predict_stage2_tabicl(
            X_tr=X_tr_fused,
            y_tr=y_c,
            X_te=X_te_fused,
            train_df=train_df,
            test_df=test_df,
            max_context=self.max_context,
            sampling_mode=self.sampling_mode,
            n_retrieval_clusters=self.n_retrieval_clusters,
            env_vec_by_env=env_vec_by_env,
            tcfg=tcfg,
            inf_cfg=inf_cfg,
            alphas=alphas,
            device=device,
            use_amp=use_amp,
            chunk_sz=chunk_sz,
            seed=self.seed + 13,
        )

        env_offset = (
            pd.Series(delta_mean).groupby(te_env_s.to_numpy()).transform("mean").to_numpy(dtype=np.float32)
        )
        delta_zero = (delta_mean - env_offset).astype(np.float32)
        delta_q_zero = (delta_q - env_offset[:, None]).astype(np.float32)

        y_pred = (mu_e_te + delta_zero).astype(np.float32)
        y_var = np.maximum(var_e_te + delta_var, 1e-6).astype(np.float32)
        scale = np.sqrt(y_var / np.maximum(delta_var, 1e-6))[:, None]
        y_q = (y_pred[:, None] + (delta_q_zero - delta_zero[:, None]) * scale).astype(np.float32)
        y_q = np.maximum.accumulate(y_q, axis=1)

        return {
            "y_pred": y_pred,
            "y_var": y_var,
            "quantiles": y_q,
            "alphas": alphas,
            "extra_cols": {
                "mu_env_tabicl": mu_e_te,
                "var_env_tabicl": var_e_te,
                "delta_tabicl": delta_zero,
                "var_gxe_tabicl": delta_var,
            },
            "info": {
                "device": device,
                "encoder_device": enc_dev,
                "best_encoder_epoch": int(best_ep),
                "ival_within_env_r": round(float(ival_r), 4),
                "use_amp": use_amp,
                "sampling_mode": self.sampling_mode,
                "n_features": int(X_tr_fused.shape[1]),
                "stage1_envs": int(n_s1_envs),
                "context_rows": int(ctx_rows),
                "total_train_rows": int(len(train_df)),
                "n_estimators": int(tcfg["n_estimators"]),
            },
        }
