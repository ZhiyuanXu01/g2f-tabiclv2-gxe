"""Leakage-free fold feature engineering and data store for G2F Maize GxE models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler


@dataclass
class G2FDataStore:
    pheno_train: pd.DataFrame
    pheno_test: pd.DataFrame
    env_df: pd.DataFrame
    X_snp: np.ndarray
    hybrid_ids: np.ndarray
    snp_ids: np.ndarray
    hybrid_to_idx: dict[str, int]
    env_to_idx: dict[str, int]
    loyo_splits: pd.DataFrame
    lolo_splits: pd.DataFrame
    prosp_2024_tags: pd.DataFrame

    @classmethod
    def load(cls, processed_dir: str | Path, splits_dir: str | Path) -> "G2FDataStore":
        pdir = Path(processed_dir)
        sdir = Path(splits_dir)

        pheno_tr = pd.read_parquet(pdir / "phenotypes_train_2014_2023.parquet")
        pheno_te = pd.read_parquet(pdir / "phenotypes_test_2024.parquet")
        env_df = pd.read_parquet(pdir / "env_features_clean.parquet")
        geno = np.load(pdir / "genotype_qc.npz", allow_pickle=False)
        loyo = pd.read_parquet(sdir / "loyo_splits.parquet")
        lolo = pd.read_parquet(sdir / "lolo_splits.parquet")
        prosp = pd.read_parquet(sdir / "prospective_2024_tags.parquet")

        for df in (pheno_tr, pheno_te, env_df, loyo, lolo, prosp):
            if "Env" in df.columns:
                df["Env"] = df["Env"].astype(str)
            if "Hybrid" in df.columns:
                df["Hybrid"] = df["Hybrid"].astype(str)
            if "Location" in df.columns:
                df["Location"] = df["Location"].astype(str)

        hybrid_ids = np.asarray(geno["hybrid_ids"], dtype=str)
        snp_ids = np.asarray(geno["snp_ids"], dtype=str)
        X_snp = np.asarray(geno["X_snp"], dtype=np.float32)

        hybrid_to_idx = {str(h): i for i, h in enumerate(hybrid_ids)}
        env_to_idx = {str(e): i for i, e in enumerate(env_df["Env"].tolist())}

        return cls(
            pheno_train=pheno_tr,
            pheno_test=pheno_te,
            env_df=env_df,
            X_snp=X_snp,
            hybrid_ids=hybrid_ids,
            snp_ids=snp_ids,
            hybrid_to_idx=hybrid_to_idx,
            env_to_idx=env_to_idx,
            loyo_splits=loyo,
            lolo_splits=lolo,
            prosp_2024_tags=prosp,
        )


def make_inner_val_mask(
    train_df: pd.DataFrame,
    val_frac: float = 0.15,
    seed: int = 42,
) -> np.ndarray:
    """Split unique training environments (stratified across years) for early stopping."""
    rng = np.random.default_rng(seed)
    env_meta = train_df[["Env", "Year"]].drop_duplicates(subset=["Env"]).sort_values(["Year", "Env"])
    val_envs: set[str] = set()

    years = sorted(env_meta["Year"].unique().tolist())
    if len(years) > 1:
        for yr in years:
            yr_envs = env_meta.loc[env_meta["Year"] == yr, "Env"].to_numpy(dtype=str)
            n_val = max(1, int(round(len(yr_envs) * val_frac))) if len(yr_envs) >= 4 else 0
            if n_val > 0:
                chosen = rng.choice(yr_envs, size=n_val, replace=False)
                val_envs.update(chosen.tolist())
    if not val_envs:
        all_envs = env_meta["Env"].to_numpy(dtype=str)
        n_val = max(1, int(round(len(all_envs) * val_frac)))
        val_envs.update(rng.choice(all_envs, size=min(n_val, len(all_envs) - 1), replace=False).tolist())

    return train_df["Env"].astype(str).isin(val_envs).to_numpy()


class FoldFeatureBuilder:
    """Fits all genotype/environment imputers, scalers, encoders, and PCAs strictly on train_df."""

    def __init__(
        self,
        n_g_pcs: int = 64,
        n_ec_pcs: int = 32,
        gxe_g_pcs: int = 16,
        gxe_e_pcs: int = 16,
        seed: int = 42,
    ) -> None:
        self.n_g_pcs = int(n_g_pcs)
        self.n_ec_pcs = int(n_ec_pcs)
        self.gxe_g_pcs = int(gxe_g_pcs)
        self.gxe_e_pcs = int(gxe_e_pcs)
        self.seed = int(seed)

    def fit(self, train_df: pd.DataFrame, store: G2FDataStore) -> "FoldFeatureBuilder":
        # 1. Genotype: fit strictly on unique genotyped training hybrids
        tr_hybrids = sorted({h for h in train_df["Hybrid"].astype(str).unique() if h in store.hybrid_to_idx})
        tr_h_idx = np.array([store.hybrid_to_idx[h] for h in tr_hybrids], dtype=np.int64)
        X_g_raw = store.X_snp[tr_h_idx].astype(np.float64, copy=True)

        snp_means = np.nanmean(X_g_raw, axis=0)
        snp_means = np.where(np.isnan(snp_means), 0.0, snp_means)
        nan_r, nan_c = np.where(np.isnan(X_g_raw))
        X_g_raw[nan_r, nan_c] = snp_means[nan_c]

        snp_stds = np.std(X_g_raw, axis=0)
        snp_stds = np.where(snp_stds < 1e-6, 1.0, snp_stds)
        X_g_std = (X_g_raw - snp_means) / snp_stds

        self.snp_means_ = snp_means.astype(np.float32)
        self.snp_stds_ = snp_stds.astype(np.float32)

        n_g_comp = min(self.n_g_pcs, X_g_std.shape[0] - 1, X_g_std.shape[1])
        self.g_pca_ = PCA(n_components=n_g_comp, random_state=self.seed)
        self.g_pca_.fit(X_g_std)

        # 2. Environment columns
        env_df = store.env_df
        self.meta_num_cols_ = ["Latitude", "Longitude", "Planting_DOY"]
        self.wx_cols_ = sorted([c for c in env_df.columns if c.startswith("wx_")])
        self.soil_cols_ = sorted([c for c in env_df.columns if c.startswith("soil_")])
        self.ec_cols_ = sorted([c for c in env_df.columns if c.startswith("ec_")])
        self.flag_cols_ = ["has_weather", "has_soil", "has_ec"]
        self.cat_cols_ = ["Treatment_clean", "Irrigated_clean"]
        self.env_base_cols_ = self.meta_num_cols_ + self.wx_cols_ + self.soil_cols_

        tr_envs = sorted(set(train_df["Env"].astype(str).unique()))
        tr_e_idx = np.array([store.env_to_idx[e] for e in tr_envs], dtype=np.int64)
        env_tr = env_df.iloc[tr_e_idx]

        # Base env imputer + scaler
        self.base_imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.base_scaler_ = StandardScaler()
        X_base_tr = self.base_imputer_.fit_transform(env_tr[self.env_base_cols_].to_numpy(dtype=np.float64))
        X_base_tr = self.base_scaler_.fit_transform(X_base_tr)

        # EC imputer + scaler + PCA
        self.ec_imputer_ = SimpleImputer(strategy="median", keep_empty_features=True)
        self.ec_scaler_ = StandardScaler()
        X_ec_tr = self.ec_imputer_.fit_transform(env_tr[self.ec_cols_].to_numpy(dtype=np.float64))
        X_ec_tr = self.ec_scaler_.fit_transform(X_ec_tr)

        n_ec_comp = min(self.n_ec_pcs, max(1, X_ec_tr.shape[0] - 1), X_ec_tr.shape[1])
        self.ec_pca_ = PCA(n_components=n_ec_comp, random_state=self.seed)
        self.ec_pca_.fit(X_ec_tr)

        # Categorical OHE
        self.cat_ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False, dtype=np.float64)
        X_cat_tr = self.cat_ohe_.fit_transform(env_tr[self.cat_cols_].astype(str))
        X_flags_tr = env_tr[self.flag_cols_].to_numpy(dtype=np.float64)

        # Compact env PCA for E-GBLUP GxE outer product (well-conditioned across ~230 envs)
        X_ec_pcs_tr = self.ec_pca_.transform(X_ec_tr)
        X_env_compact_tr = np.hstack([X_base_tr, X_ec_pcs_tr, X_cat_tr, X_flags_tr])
        n_ge_e = min(self.gxe_e_pcs, max(1, X_env_compact_tr.shape[0] - 1), X_env_compact_tr.shape[1])
        self.e_gxe_pca_ = PCA(n_components=n_ge_e, random_state=self.seed)
        self.e_gxe_pca_.fit(X_env_compact_tr)

        # Cache feature names
        cat_names = [f"cat_{c}" for c in self.cat_ohe_.get_feature_names_out(self.cat_cols_)]
        self.g_pc_names_ = [f"g_pc_{i}" for i in range(self.g_pca_.n_components_)]
        self.ec_pc_names_ = [f"ec_pc_{i}" for i in range(self.ec_pca_.n_components_)]
        self.env_compact_names_ = (
            self.env_base_cols_ + self.ec_pc_names_ + cat_names + self.flag_cols_
        )
        self.tabular_feature_names_ = self.g_pc_names_ + ["has_genotype"] + self.env_compact_names_
        return self

    def _transform_unique_hybrids(self, hybrids: list[str], store: G2FDataStore) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (X_g_full_std, X_g_pcs, has_geno) aligned with `hybrids`."""
        n = len(hybrids)
        n_snps = len(self.snp_means_)
        X_g_std = np.zeros((n, n_snps), dtype=np.float32)
        has_geno = np.zeros(n, dtype=np.float32)

        valid_pos: list[int] = []
        valid_idx: list[int] = []
        for i, h in enumerate(hybrids):
            idx = store.hybrid_to_idx.get(h)
            if idx is not None:
                valid_pos.append(i)
                valid_idx.append(idx)
                has_geno[i] = 1.0

        if valid_idx:
            sub = store.X_snp[np.array(valid_idx, dtype=np.int64)].astype(np.float32, copy=True)
            nan_r, nan_c = np.where(np.isnan(sub))
            if len(nan_r) > 0:
                sub[nan_r, nan_c] = self.snp_means_[nan_c]
            sub = (sub - self.snp_means_) / self.snp_stds_
            X_g_std[np.array(valid_pos, dtype=np.int64)] = sub

        X_g_pcs = self.g_pca_.transform(X_g_std).astype(np.float32)
        # Zero out PCs when genotype is missing so missing hybrids sit at origin
        X_g_pcs[has_geno == 0.0] = 0.0
        return X_g_std, X_g_pcs, has_geno

    def _transform_unique_envs(self, envs: list[str], store: G2FDataStore) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Returns (X_env_compact, X_env_full, X_env_gxe_pcs) aligned with `envs`."""
        e_idx = np.array([store.env_to_idx[e] for e in envs], dtype=np.int64)
        env_sub = store.env_df.iloc[e_idx]

        X_base = self.base_scaler_.transform(
            self.base_imputer_.transform(env_sub[self.env_base_cols_].to_numpy(dtype=np.float64))
        )
        X_ec_full = self.ec_scaler_.transform(
            self.ec_imputer_.transform(env_sub[self.ec_cols_].to_numpy(dtype=np.float64))
        )
        X_ec_pcs = self.ec_pca_.transform(X_ec_full)
        X_cat = self.cat_ohe_.transform(env_sub[self.cat_cols_].astype(str))
        X_flags = env_sub[self.flag_cols_].to_numpy(dtype=np.float64)

        X_env_compact = np.hstack([X_base, X_ec_pcs, X_cat, X_flags]).astype(np.float32)
        X_env_full = np.hstack([X_base, X_ec_full, X_cat, X_flags]).astype(np.float32)
        X_env_gxe_pcs = self.e_gxe_pca_.transform(X_env_compact).astype(np.float32)
        return X_env_compact, X_env_full, X_env_gxe_pcs

    def _map_rows(self, df: pd.DataFrame, store: G2FDataStore):
        uniq_h = df["Hybrid"].astype(str).unique().tolist()
        uniq_e = df["Env"].astype(str).unique().tolist()
        h_map = {h: i for i, h in enumerate(uniq_h)}
        e_map = {e: i for i, e in enumerate(uniq_e)}
        row_h_idx = np.array([h_map[h] for h in df["Hybrid"].astype(str)], dtype=np.int64)
        row_e_idx = np.array([e_map[e] for e in df["Env"].astype(str)], dtype=np.int64)
        return uniq_h, uniq_e, row_h_idx, row_e_idx

    def transform_tabular(self, df: pd.DataFrame, store: G2FDataStore) -> tuple[np.ndarray, list[str]]:
        uniq_h, uniq_e, row_h, row_e = self._map_rows(df, store)
        _, X_g_pcs, has_geno = self._transform_unique_hybrids(uniq_h, store)
        X_env_compact, _, _ = self._transform_unique_envs(uniq_e, store)
        X = np.hstack(
            [
                X_g_pcs[row_h],
                has_geno[row_h, None],
                X_env_compact[row_e],
            ]
        ).astype(np.float32, copy=False)
        X = np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)
        return X, self.tabular_feature_names_

    def transform_egblup(self, df: pd.DataFrame, store: G2FDataStore) -> np.ndarray:
        uniq_h, uniq_e, row_h, row_e = self._map_rows(df, store)
        X_g_full, X_g_pcs, has_geno = self._transform_unique_hybrids(uniq_h, store)
        X_env_compact, _, X_env_gxe_pcs = self._transform_unique_envs(uniq_e, store)

        g_sub = X_g_pcs[:, : min(self.gxe_g_pcs, X_g_pcs.shape[1])]
        e_sub = X_env_gxe_pcs[:, : min(self.gxe_e_pcs, X_env_gxe_pcs.shape[1])]

        G_block = np.hstack([X_g_full[row_h], has_geno[row_h, None]])
        E_block = X_env_compact[row_e]
        GE_block = (g_sub[row_h][:, :, None] * e_sub[row_e][:, None, :]).reshape(len(df), -1)

        # Variance-component scaling so each block contributes comparably to Ridge penalty
        G_block = G_block / np.sqrt(max(1, G_block.shape[1]))
        E_block = E_block / np.sqrt(max(1, E_block.shape[1]))
        GE_block = GE_block / np.sqrt(max(1, GE_block.shape[1]))

        self.egblup_block_dims_ = (G_block.shape[1], E_block.shape[1], GE_block.shape[1])

        X = np.hstack([G_block, E_block, GE_block]).astype(np.float32, copy=False)
        return np.nan_to_num(X, nan=0.0, posinf=0.0, neginf=0.0)

    def transform_neural(self, df: pd.DataFrame, store: G2FDataStore) -> tuple[np.ndarray, np.ndarray]:
        uniq_h, uniq_e, row_h, row_e = self._map_rows(df, store)
        _, X_g_pcs, has_geno = self._transform_unique_hybrids(uniq_h, store)
        X_env_compact, _, _ = self._transform_unique_envs(uniq_e, store)

        X_g = np.hstack([X_g_pcs[row_h], has_geno[row_h, None]]).astype(np.float32, copy=False)
        X_e = X_env_compact[row_e].astype(np.float32, copy=False)
        return (
            np.nan_to_num(X_g, nan=0.0, posinf=0.0, neginf=0.0),
            np.nan_to_num(X_e, nan=0.0, posinf=0.0, neginf=0.0),
        )
