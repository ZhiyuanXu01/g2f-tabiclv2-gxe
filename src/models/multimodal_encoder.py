"""Leak-free Daily Weather Sequence Builder and PyTorch Multimodal GxE Encoder (1D-CNN + MLP)."""

from __future__ import annotations

import copy
import gc
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

from src.metrics import evaluate_predictions

DAILY_WEATHER_CHANNELS = [
    "T2M",
    "T2M_MAX",
    "T2M_MIN",
    "T2MDEW",
    "T2MWET",
    "RH2M",
    "QV2M",
    "PS",
    "WS2M",
    "ALLSKY_SFC_SW_DWN",
    "PRECTOTCORR",
]


class DailyWeatherTensorBuilder:
    """Resamples variable-length daily weather per Env to (11, seq_len) with train-only scaling."""

    def __init__(self, weather_daily_path: str | Path, seq_len: int = 128) -> None:
        self.seq_len = int(seq_len)
        df = pd.read_parquet(weather_daily_path)
        df["Env"] = df["Env"].astype(str)
        df = df.sort_values(["Env", "day_idx"])

        self.channels = [c for c in DAILY_WEATHER_CHANNELS if c in df.columns]
        self._raw_by_env: dict[str, np.ndarray] = {}
        x_target = np.linspace(0.0, 1.0, self.seq_len, dtype=np.float64)

        for env, grp in df.groupby("Env", sort=False):
            mat = grp[self.channels].to_numpy(dtype=np.float64)
            n_days = mat.shape[0]
            out = np.zeros((len(self.channels), self.seq_len), dtype=np.float32)

            if n_days == 1:
                vals = np.nan_to_num(mat[0], nan=0.0)
                out[:, :] = vals[:, None].astype(np.float32)
            else:
                x_src = np.linspace(0.0, 1.0, n_days, dtype=np.float64)
                for c_idx in range(len(self.channels)):
                    col = mat[:, c_idx]
                    valid = np.isfinite(col)
                    if not valid.any():
                        continue
                    if valid.sum() == 1:
                        out[c_idx, :] = float(col[valid][0])
                    else:
                        filled = np.interp(x_src, x_src[valid], col[valid])
                        out[c_idx, :] = np.interp(x_target, x_src, filled).astype(np.float32)
            self._raw_by_env[str(env)] = out

        self.chan_mean_: np.ndarray | None = None
        self.chan_std_: np.ndarray | None = None

    def fit(self, train_envs: list[str] | set[str]) -> "DailyWeatherTensorBuilder":
        tensors = [self._raw_by_env[e] for e in sorted(set(train_envs)) if e in self._raw_by_env]
        if not tensors:
            self.chan_mean_ = np.zeros((len(self.channels), 1), dtype=np.float32)
            self.chan_std_ = np.ones((len(self.channels), 1), dtype=np.float32)
            return self
        stacked = np.stack(tensors, axis=0)  # (N_env, C, L)
        mean = stacked.mean(axis=(0, 2), keepdims=False).astype(np.float32)
        std = stacked.std(axis=(0, 2), keepdims=False).astype(np.float32)
        std = np.where(std < 1e-6, 1.0, std)
        self.chan_mean_ = mean[:, None]
        self.chan_std_ = std[:, None]
        return self

    def transform(self, envs: list[str]) -> np.ndarray:
        if self.chan_mean_ is None or self.chan_std_ is None:
            raise RuntimeError("DailyWeatherTensorBuilder must be fit() before transform().")
        n = len(envs)
        c = len(self.channels)
        out = np.zeros((n, c, self.seq_len), dtype=np.float32)
        for i, env in enumerate(envs):
            raw = self._raw_by_env.get(str(env))
            if raw is not None:
                out[i] = (raw - self.chan_mean_) / self.chan_std_
        return np.nan_to_num(out, nan=0.0, posinf=0.0, neginf=0.0)


class _ResidualMLP(nn.Module):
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


class DailyWeather1DCNN(nn.Module):
    """3-layer 1D-CNN over resampled 128-step daily weather trajectories."""

    def __init__(self, in_channels: int = 11, cnn_channels: int = 48, out_dim: int = 48, dropout: float = 0.25) -> None:
        super().__init__()
        c_mid = max(16, (cnn_channels * 2) // 3)
        self.conv1 = nn.Sequential(
            nn.Conv1d(in_channels, c_mid, kernel_size=7, padding=3),
            nn.GroupNorm(4, c_mid),
            nn.SiLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv1d(c_mid, cnn_channels, kernel_size=5, padding=2),
            nn.GroupNorm(4, cnn_channels),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.conv3 = nn.Sequential(
            nn.Conv1d(cnn_channels, cnn_channels, kernel_size=3, padding=1),
            nn.GroupNorm(4, cnn_channels),
            nn.SiLU(),
        )
        self.skip = nn.Conv1d(c_mid, cnn_channels, kernel_size=1)
        self.proj = nn.Sequential(
            nn.Linear(cnn_channels * 2, out_dim),
            nn.LayerNorm(out_dim),
            nn.SiLU(),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h1 = self.conv1(x)
        h2 = self.conv2(h1)
        h3 = self.conv3(h2) + self.skip(h1)
        pooled = torch.cat([h3.mean(dim=-1), h3.amax(dim=-1)], dim=-1)
        return self.proj(pooled)


class MultimodalGxENet(nn.Module):
    """Genotype Residual MLP + Daily-Weather 1D-CNN + Static-Env MLP with GxE fusion."""

    def __init__(
        self,
        g_dim: int,
        e_static_dim: int,
        wx_channels: int = 11,
        g_hidden: int = 192,
        e_static_hidden: int = 128,
        cnn_channels: int = 48,
        embed_dim: int = 64,
        dropout: float = 0.35,
    ) -> None:
        super().__init__()
        self.g_branch = _ResidualMLP(g_dim, g_hidden, embed_dim, dropout)
        self.wx_cnn = DailyWeather1DCNN(wx_channels, cnn_channels, out_dim=48, dropout=dropout * 0.7)
        self.e_static_branch = _ResidualMLP(e_static_dim, e_static_hidden, 48, dropout)
        self.e_fusion = nn.Sequential(
            nn.Linear(48 + 48, embed_dim),
            nn.LayerNorm(embed_dim),
            nn.SiLU(),
        )
        self.head = nn.Sequential(
            nn.Linear(embed_dim * 3, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1),
        )

    def encode(self, x_g: torch.Tensor, x_e_static: torch.Tensor, x_wx_seq: torch.Tensor) -> torch.Tensor:
        z_g = self.g_branch(x_g)
        z_wx = self.wx_cnn(x_wx_seq)
        z_es = self.e_static_branch(x_e_static)
        z_e = self.e_fusion(torch.cat([z_wx, z_es], dim=-1))
        return torch.cat([z_g, z_e, z_g * z_e], dim=-1)

    def forward(self, x_g: torch.Tensor, x_e_static: torch.Tensor, x_wx_seq: torch.Tensor) -> torch.Tensor:
        return self.head(self.encode(x_g, x_e_static, x_wx_seq)).squeeze(-1)


def _to_writable(arr: np.ndarray, dtype=None) -> np.ndarray:
    """Return a writable C-contiguous NumPy view/copy so PyTorch avoids CoW read-only warnings."""
    target_dtype = np.dtype(dtype) if dtype is not None else arr.dtype
    if not arr.flags.writeable or not arr.flags.c_contiguous or arr.dtype != target_dtype:
        return np.array(arr, dtype=target_dtype, copy=True)
    return arr


def train_multimodal_within_env_encoder(
    X_g_tr: np.ndarray,
    X_e_static_tr: np.ndarray,
    wx_seq_tr_unique: np.ndarray,
    row_e_tr_idx: np.ndarray,
    y_c_tr: np.ndarray,
    inner_val_mask: np.ndarray,
    tr_envs_series: pd.Series,
    X_g_te: np.ndarray,
    X_e_static_te: np.ndarray,
    wx_seq_te_unique: np.ndarray,
    row_e_te_idx: np.ndarray,
    mcfg: dict,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray, int, float, str]:
    """Train MultimodalGxENet strictly on ~inner_val_mask and extract 192-dim GxE embeddings."""
    torch.manual_seed(int(seed))
    np.random.seed(int(seed))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    device_label = f"cuda:{torch.cuda.get_device_name(0)}" if device.type == "cuda" else "cpu"

    itr_mask = ~inner_val_mask
    y_itr = y_c_tr[itr_mask]
    y_sd = max(float(y_itr.std()), 1e-6)
    y_itr_std = (y_itr / y_sd).astype(np.float32)

    batch_size = int(mcfg["batch_size"])
    max_epochs = int(mcfg["max_epochs"])
    patience = int(mcfg["patience"])
    env_noise_std = float(mcfg["env_noise_std"])

    wx_tr_t = torch.from_numpy(_to_writable(wx_seq_tr_unique))
    wx_te_t = torch.from_numpy(_to_writable(wx_seq_te_unique))

    tr_ds = TensorDataset(
        torch.from_numpy(_to_writable(X_g_tr[itr_mask])),
        torch.from_numpy(_to_writable(X_e_static_tr[itr_mask])),
        torch.from_numpy(_to_writable(row_e_tr_idx[itr_mask])),
        torch.from_numpy(_to_writable(y_itr_std)),
    )
    tr_loader = DataLoader(tr_ds, batch_size=batch_size, shuffle=True, drop_last=False)

    net = MultimodalGxENet(
        g_dim=X_g_tr.shape[1],
        e_static_dim=X_e_static_tr.shape[1],
        wx_channels=wx_seq_tr_unique.shape[1],
        g_hidden=int(mcfg["g_hidden"]),
        e_static_hidden=int(mcfg["e_static_hidden"]),
        cnn_channels=int(mcfg["cnn_channels"]),
        embed_dim=int(mcfg["embed_dim"]),
        dropout=float(mcfg["dropout"]),
    ).to(device)

    optimizer = torch.optim.AdamW(
        net.parameters(), lr=float(mcfg["lr"]), weight_decay=float(mcfg["weight_decay"])
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=max_epochs)
    loss_fn = nn.MSELoss()

    ival_df = pd.DataFrame(
        {
            "Env": tr_envs_series.iloc[inner_val_mask].astype(str).to_numpy(),
            "y_c": y_c_tr[inner_val_mask],
        }
    )
    X_g_iv = X_g_tr[inner_val_mask]
    X_es_iv = X_e_static_tr[inner_val_mask]
    e_idx_iv = row_e_tr_idx[inner_val_mask]

    best_val_r = -1e9
    best_epoch = 0
    best_state = copy.deepcopy(net.state_dict())
    no_improve = 0

    for epoch in range(1, max_epochs + 1):
        net.train()
        for bg, bes, be_idx, by in tr_loader:
            bg = bg.to(device)
            bes = bes.to(device)
            bwx = wx_tr_t[be_idx].to(device)
            if env_noise_std > 0.0:
                bes = bes + torch.randn_like(bes) * env_noise_std
                bwx = bwx + torch.randn_like(bwx) * env_noise_std
            by = by.to(device)

            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(net(bg, bes, bwx), by)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.0)
            optimizer.step()
        scheduler.step()

        net.eval()
        vp_parts = []
        with torch.no_grad():
            for s in range(0, len(X_g_iv), batch_size * 2):
                e = min(s + batch_size * 2, len(X_g_iv))
                out = net(
                    torch.from_numpy(_to_writable(X_g_iv[s:e])).to(device),
                    torch.from_numpy(_to_writable(X_es_iv[s:e])).to(device),
                    wx_tr_t[e_idx_iv[s:e]].to(device),
                )
                vp_parts.append(out.cpu().numpy())
        ival_df["y_pred"] = np.concatenate(vp_parts) * y_sd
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

    def _encode_split(xg: np.ndarray, xes: np.ndarray, wx_t: torch.Tensor, e_idx: np.ndarray) -> np.ndarray:
        parts = []
        with torch.no_grad():
            for s in range(0, len(xg), batch_size * 2):
                e = min(s + batch_size * 2, len(xg))
                z = net.encode(
                    torch.from_numpy(_to_writable(xg[s:e])).to(device),
                    torch.from_numpy(_to_writable(xes[s:e])).to(device),
                    wx_t[e_idx[s:e]].to(device),
                )
                parts.append(z.cpu().numpy())
        return np.concatenate(parts, axis=0).astype(np.float32)

    z_tr = _encode_split(X_g_tr, X_e_static_tr, wx_tr_t, row_e_tr_idx)
    z_te = _encode_split(X_g_te, X_e_static_te, wx_te_t, row_e_te_idx)
    del net, optimizer, scheduler, tr_loader, tr_ds, wx_tr_t, wx_te_t
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()
    return z_tr, z_te, best_epoch, best_val_r, device_label
