"""PyTorch Dual-Branch GxE Neural Encoder + MLP Baseline Model."""

from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.features import FoldFeatureBuilder, G2FDataStore
from src.metrics import evaluate_predictions


def select_torch_device(device_mode: str = "auto") -> tuple[torch.device, str]:
    # Empirically benchmarked on RX 7800 XT (1024x2303 MLP): CPU (0.665s/30 steps) beats
    # DirectML (0.873s/30 steps) because AdamW triggers aten::lerp.Scalar_out CPU fallback.
    if device_mode in ("auto", "cpu"):
        return torch.device("cpu"), "cpu"
    if device_mode == "dml":
        import torch_directml

        if torch_directml.is_available():
            dev = torch_directml.device()
            a = torch.randn((4, 8), device=dev)
            _ = (a @ a.T).sum().item()
            return dev, f"directml:{torch_directml.device_name(0).strip()}"
    return torch.device("cpu"), "cpu"


class ResidualMLPBlock(nn.Module):
    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, dropout: float) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )
        self.skip = nn.Linear(in_dim, out_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x) + self.skip(x)


class DualBranchGxENet(nn.Module):
    """Dual-branch residual encoder with explicit GxE interaction fusion."""

    def __init__(
        self,
        g_dim: int,
        e_dim: int,
        g_hidden: int = 256,
        e_hidden: int = 128,
        embed_dim: int = 64,
        dropout: float = 0.25,
    ) -> None:
        super().__init__()
        self.g_branch = ResidualMLPBlock(g_dim, g_hidden, embed_dim, dropout)
        self.e_branch = ResidualMLPBlock(e_dim, e_hidden, embed_dim, dropout)
        fusion_dim = embed_dim * 3
        self.head = nn.Sequential(
            nn.Linear(fusion_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode(self, x_g: torch.Tensor, x_e: torch.Tensor) -> torch.Tensor:
        z_g = self.g_branch(x_g)
        z_e = self.e_branch(x_e)
        return torch.cat([z_g, z_e, z_g * z_e], dim=-1)

    def forward(self, x_g: torch.Tensor, x_e: torch.Tensor) -> torch.Tensor:
        z = self.encode(x_g, x_e)
        return self.head(z).squeeze(-1)


class MLPBaselineModel:
    name = "mlp"

    def __init__(self, params: dict, seed: int = 42, device_mode: str = "auto") -> None:
        self.params = dict(params)
        self.seed = int(seed)
        self.device_mode = device_mode

    def fit_predict(
        self,
        train_df: pd.DataFrame,
        test_df: pd.DataFrame,
        inner_val_mask: np.ndarray,
        builder: FoldFeatureBuilder,
        store: G2FDataStore,
    ) -> tuple[np.ndarray, dict]:
        torch.manual_seed(self.seed)
        np.random.seed(self.seed)
        device, device_label = select_torch_device(self.device_mode)

        X_g_tr, X_e_tr = builder.transform_neural(train_df, store)
        X_g_te, X_e_te = builder.transform_neural(test_df, store)
        y_tr = train_df["Yield_Mg_ha"].to_numpy(dtype=np.float32)

        itr_mask = ~inner_val_mask
        y_itr = y_tr[itr_mask]
        y_mu = float(y_itr.mean())
        y_sd = max(float(y_itr.std()), 1e-6)
        y_itr_std = ((y_itr - y_mu) / y_sd).astype(np.float32)

        batch_size = int(self.params.get("batch_size", 1024))
        max_epochs = int(self.params.get("max_epochs", 40))
        patience = int(self.params.get("patience", 8))
        lr = float(self.params.get("lr", 5e-4))
        weight_decay = float(self.params.get("weight_decay", 1e-2))
        env_noise_std = float(self.params.get("env_noise_std", 0.05))

        tr_ds = TensorDataset(
            torch.from_numpy(X_g_tr[itr_mask]),
            torch.from_numpy(X_e_tr[itr_mask]),
            torch.from_numpy(y_itr_std),
        )
        tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

        model = DualBranchGxENet(
            g_dim=X_g_tr.shape[1],
            e_dim=X_e_tr.shape[1],
            g_hidden=int(self.params.get("g_hidden", 256)),
            e_hidden=int(self.params.get("e_hidden", 128)),
            embed_dim=int(self.params.get("embed_dim", 64)),
            dropout=float(self.params.get("dropout", 0.25)),
        ).to(device)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
        loss_fn = nn.MSELoss()

        ival_df = train_df.loc[inner_val_mask, ["Env", "Yield_Mg_ha"]].copy()
        X_g_ival = X_g_tr[inner_val_mask]
        X_e_ival = X_e_tr[inner_val_mask]

        best_val_rmse = float("inf")
        best_val_r = float("nan")
        best_epoch = 0
        best_state = copy.deepcopy(model.state_dict())
        no_improve = 0

        for epoch in range(1, max_epochs + 1):
            model.train()
            for bg, be, by in tr_loader:
                bg = bg.to(device)
                be = be.to(device)
                if env_noise_std > 0.0:
                    be = be + torch.randn_like(be) * env_noise_std
                by = by.to(device)
                optimizer.zero_grad(set_to_none=True)
                out = model(bg, be)
                loss = loss_fn(out, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
            scheduler.step()

            val_preds = self._predict_batched(model, X_g_ival, X_e_ival, batch_size, device) * y_sd + y_mu
            ival_df["y_pred"] = val_preds
            val_sum, _ = evaluate_predictions(ival_df, min_env_n=5)
            val_rmse = float(val_sum["mean_env_rmse"])
            if np.isnan(val_rmse):
                val_rmse = float(val_sum["global_rmse"])

            if val_rmse < best_val_rmse - 1e-4:
                best_val_rmse = val_rmse
                best_val_r = float(val_sum["mean_env_r"])
                best_epoch = epoch
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                no_improve = 0
            else:
                no_improve += 1
                if no_improve >= patience:
                    break

        model.load_state_dict({k: v.to(device) for k, v in best_state.items()})
        y_pred = self._predict_batched(model, X_g_te, X_e_te, batch_size, device) * y_sd + y_mu

        info = {
            "device": device_label,
            "best_epoch": int(best_epoch),
            "inner_val_mean_env_rmse": round(best_val_rmse, 4),
            "inner_val_mean_env_r": round(best_val_r, 4) if np.isfinite(best_val_r) else None,
            "g_dim": int(X_g_tr.shape[1]),
            "e_dim": int(X_e_tr.shape[1]),
        }
        return y_pred.astype(np.float32), info

    @staticmethod
    def _predict_batched(
        model: DualBranchGxENet,
        X_g: np.ndarray,
        X_e: np.ndarray,
        batch_size: int,
        device: torch.device,
    ) -> np.ndarray:
        model.eval()
        preds: list[np.ndarray] = []
        with torch.no_grad():
            for start in range(0, len(X_g), batch_size * 2):
                end = min(start + batch_size * 2, len(X_g))
                bg = torch.from_numpy(X_g[start:end]).to(device)
                be = torch.from_numpy(X_e[start:end]).to(device)
                out = model(bg, be).detach().cpu().numpy()
                preds.append(out)
        return np.concatenate(preds, axis=0)
