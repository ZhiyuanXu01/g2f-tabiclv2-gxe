"""Deterministic, leak-free cleaning and splitting pipeline for G2F 2024 Maize GxE dataset."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.decomposition import PCA
from sklearn.model_selection import GroupKFold


def sanitize_col(name: str) -> str:
    s = re.sub(r"[^0-9a-zA-Z_]+", "_", name.strip())
    s = re.sub(r"_+", "_", s).strip("_")
    return s


def extract_location(env_series: pd.Series, trait_loc_map: dict[str, str] | None = None) -> pd.Series:
    if trait_loc_map:
        mapped = env_series.map(trait_loc_map)
        fallback = env_series.str.rsplit("_", n=1).str[0]
        return mapped.fillna(fallback).astype(str)
    return env_series.str.rsplit("_", n=1).str[0].astype(str)


def standardize_treatment(val: object) -> str:
    if pd.isna(val):
        return "Unknown"
    s = str(val).strip().lower()
    if not s or s == "nan":
        return "Unknown"
    if "standard" in s and "irrigated" in s:
        return "Irrigated"
    if s == "standard":
        return "Standard"
    if "drought" in s:
        return "Drought"
    if "dryland" in s or "dry land" in s:
        return "Dryland"
    if "irrigated" in s:
        return "Irrigated"
    if "disease" in s:
        return "Disease"
    if "late" in s:
        return "Late_Planting"
    if "early" in s:
        return "Early_Planting"
    if "low n" in s:
        return "Low_N"
    return "Other"


def standardize_irrigated(val: object) -> str:
    if pd.isna(val):
        return "Unknown"
    s = str(val).strip().lower()
    if s in {"yes", "y", "true", "1", "irrigated"}:
        return "Yes"
    if s in {"no", "n", "false", "0", "non-irrigated", "rainfed", "dryland"}:
        return "No"
    return "Unknown"


def parse_doy(series: pd.Series) -> pd.Series:
    dt = pd.to_datetime(series, format="mixed", errors="coerce")
    return dt.dt.dayofyear.astype("float32")


def compute_vpd_kpa(t2m: np.ndarray, rh2m: np.ndarray) -> np.ndarray:
    """Saturation vapor pressure via Tetens formula minus actual vapor pressure (kPa)."""
    es = 0.6108 * np.exp((17.27 * t2m) / (t2m + 237.3))
    vpd = es * (1.0 - np.clip(rh2m, 0.0, 100.0) / 100.0)
    return np.maximum(vpd, 0.0)


def max_consecutive_dry(precip: np.ndarray, threshold_mm: float) -> float:
    valid = ~np.isnan(precip)
    if not valid.any():
        return float("nan")
    best = 0
    cur = 0
    for val, ok in zip(precip, valid):
        if ok and val < threshold_mm:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return float(best)


def clean_phenotypes(raw_dir: Path, cfg: dict, audit: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame, dict[str, str], pd.DataFrame]:
    y_col = cfg["phenotypes"]["yield_col"]
    y_min = float(cfg["phenotypes"]["yield_min_exclusive"])
    y_max = float(cfg["phenotypes"]["yield_max_inclusive"])
    aux_cols = [c for c in cfg["phenotypes"]["aux_harvest_traits"]]

    tr_raw = pd.read_csv(raw_dir / "Training_data/1_Training_Trait_Data_2014_2023.csv", low_memory=False)
    te_raw = pd.read_csv(raw_dir / "Testing_data/7_Testing_Observed_Values.csv", low_memory=False)

    n_tr_raw = len(tr_raw)
    tr_raw["Env"] = tr_raw["Env"].astype(str).str.strip()
    tr_raw["Hybrid"] = tr_raw["Hybrid"].astype(str).str.strip()
    tr_raw["Field_Location"] = tr_raw["Field_Location"].astype(str).str.strip()
    tr_raw[y_col] = pd.to_numeric(tr_raw[y_col], errors="coerce")

    tr_valid = tr_raw.dropna(subset=["Env", "Hybrid", y_col]).copy()
    tr_valid = tr_valid[(tr_valid["Env"] != "") & (tr_valid["Hybrid"] != "")]
    n_after_na = len(tr_valid)

    outlier_mask = (tr_valid[y_col] <= y_min) | (tr_valid[y_col] > y_max)
    dropped_outliers = tr_valid.loc[outlier_mask, ["Env", "Hybrid", y_col]].to_dict(orient="records")
    tr_valid = tr_valid.loc[~outlier_mask].copy()
    n_after_outlier = len(tr_valid)

    # Map Env -> true Field_Location (fixes MOH1_1_2018 / MOH1_2_2018 -> MOH1)
    env_loc_df = (
        tr_raw[["Env", "Field_Location"]]
        .dropna()
        .drop_duplicates(subset=["Env"])
    )
    trait_loc_map = dict(zip(env_loc_df["Env"].astype(str), env_loc_df["Field_Location"].astype(str)))

    # Extract per-Env planting DOY for training (without using Date_Harvested!)
    tr_raw["_plant_doy"] = parse_doy(tr_raw["Date_Planted"])
    train_env_planting_doy = (
        tr_raw.groupby("Env", as_index=True)["_plant_doy"].median().to_dict()
    )

    # Aggregate plot-level training records to unique (Env, Hybrid) level
    agg_tr = (
        tr_valid.groupby(["Env", "Hybrid"], as_index=False)
        .agg(
            Yield_Mg_ha=(y_col, "mean"),
            yield_std=(y_col, "std"),
            n_plots=(y_col, "count"),
            Year=("Year", "first"),
        )
    )
    agg_tr["Env"] = agg_tr["Env"].astype(str)
    agg_tr["Hybrid"] = agg_tr["Hybrid"].astype(str)
    agg_tr["Year"] = agg_tr["Year"].astype("int32")
    agg_tr["Yield_Mg_ha"] = agg_tr["Yield_Mg_ha"].astype("float32")
    agg_tr["yield_std"] = agg_tr["yield_std"].astype("float32")
    agg_tr["n_plots"] = agg_tr["n_plots"].astype("int32")
    agg_tr["Location"] = extract_location(agg_tr["Env"], trait_loc_map)
    agg_tr["State"] = agg_tr["Location"].str[:2].astype(str)

    # Save harvest-time auxiliary traits separately so they cannot leak into prediction features
    present_aux = [c for c in aux_cols if c in tr_valid.columns]
    aux_agg_spec = {c: (c, "mean") for c in present_aux}
    aux_agg_spec["n_plots"] = (y_col, "count")
    aux_df = tr_valid.groupby(["Env", "Hybrid"], as_index=False).agg(**aux_agg_spec)
    aux_df["Env"] = aux_df["Env"].astype(str)
    aux_df["Hybrid"] = aux_df["Hybrid"].astype(str)

    # Clean 2024 test observed table
    n_te_raw = len(te_raw)
    te_raw["Env"] = te_raw["Env"].astype(str).str.strip()
    te_raw["Hybrid"] = te_raw["Hybrid"].astype(str).str.strip()
    te_raw[y_col] = pd.to_numeric(te_raw[y_col], errors="coerce")
    te_clean = te_raw.dropna(subset=["Env", "Hybrid", y_col]).copy()
    te_clean = te_clean[(te_clean[y_col] > y_min) & (te_clean[y_col] <= y_max)].copy()
    if te_clean.duplicated(subset=["Env", "Hybrid"]).any():
        te_clean = te_clean.groupby(["Env", "Hybrid"], as_index=False)[y_col].mean()

    te_clean["Year"] = np.int32(2024)
    te_clean["yield_std"] = np.float32(np.nan)
    te_clean["n_plots"] = np.int32(1)
    te_clean["Yield_Mg_ha"] = te_clean[y_col].astype("float32")
    te_clean["Location"] = extract_location(te_clean["Env"], trait_loc_map)
    te_clean["State"] = te_clean["Location"].str[:2].astype(str)

    cols_order = ["Env", "Hybrid", "Yield_Mg_ha", "yield_std", "n_plots", "Year", "Location", "State"]
    agg_tr = agg_tr[cols_order].sort_values(["Year", "Env", "Hybrid"]).reset_index(drop=True)
    te_clean = te_clean[cols_order].sort_values(["Env", "Hybrid"]).reset_index(drop=True)

    audit["phenotypes"] = {
        "train_raw_plots": int(n_tr_raw),
        "train_after_drop_na": int(n_after_na),
        "train_after_outlier_filter": int(n_after_outlier),
        "train_dropped_outliers": dropped_outliers,
        "train_agg_env_hybrid_rows": int(len(agg_tr)),
        "train_unique_envs": int(agg_tr["Env"].nunique()),
        "train_unique_locations": int(agg_tr["Location"].nunique()),
        "train_unique_hybrids": int(agg_tr["Hybrid"].nunique()),
        "test_raw_rows": int(n_te_raw),
        "test_clean_rows": int(len(te_clean)),
        "test_unique_envs": int(te_clean["Env"].nunique()),
        "test_unique_locations": int(te_clean["Location"].nunique()),
        "test_unique_hybrids": int(te_clean["Hybrid"].nunique()),
    }
    planting_df = pd.DataFrame(
        {
            "Env": list(train_env_planting_doy.keys()),
            "Planting_DOY_trait": list(train_env_planting_doy.values()),
        }
    )
    return agg_tr, te_clean, aux_df, trait_loc_map, planting_df


def clean_genotype(raw_dir: Path, processed_dir: Path, cfg: dict, pheno_tr: pd.DataFrame, pheno_te: pd.DataFrame, audit: dict) -> set[str]:
    geno_path = raw_dir / "Training_data/5_Genotype_Data_All_2014_2025_Hybrids_numerical.txt"
    max_miss = float(cfg["genotype"]["max_missing_rate"])
    min_maf = float(cfg["genotype"]["min_maf"])
    min_var = float(cfg["genotype"]["min_variance"])

    # Skip line 0 ("<Numeric>"), line 1 is "<Marker>\tSNP1\t..."
    df = pd.read_csv(
        geno_path,
        sep="\t",
        skiprows=1,
        na_values=["NA", "NaN", ""],
        low_memory=False,
    )
    id_col = df.columns[0]
    df[id_col] = df[id_col].astype(str).str.strip()
    n_rows_raw = len(df)
    n_snps_raw = df.shape[1] - 1

    dup_count = int(df[id_col].duplicated().sum())
    if dup_count > 0:
        df = df.drop_duplicates(subset=[id_col], keep="first").reset_index(drop=True)

    hybrid_ids = np.asarray(df[id_col].tolist(), dtype=str)
    snp_ids_all = np.asarray(df.columns[1:].tolist(), dtype=str)
    X = df.iloc[:, 1:].to_numpy(dtype=np.float32, copy=True)

    # 0/0.5/1 dosage encoding -> allele frequency p = mean(X)
    miss_rate = np.mean(np.isnan(X), axis=0).astype(np.float32)
    with np.errstate(invalid="ignore"):
        p = np.nanmean(X, axis=0)
        var = np.nanvar(X, axis=0)
    maf = np.minimum(p, 1.0 - p).astype(np.float32)

    keep_mask = (
        (~np.isnan(maf))
        & (miss_rate <= max_miss)
        & (maf >= min_maf)
        & (var > min_var)
    )

    X_qc = X[:, keep_mask].astype(np.float32, copy=False)
    snp_ids_qc = snp_ids_all[keep_mask]
    maf_qc = maf[keep_mask]
    miss_qc = miss_rate[keep_mask]

    np.savez_compressed(
        processed_dir / "genotype_qc.npz",
        X_snp=X_qc,
        hybrid_ids=hybrid_ids,
        snp_ids=snp_ids_qc,
        maf=maf_qc,
        snp_missing_rate=miss_qc,
    )

    # Exploratory PCA variance explained computed strictly on training hybrids (audit only)
    geno_idx = {h: i for i, h in enumerate(hybrid_ids)}
    tr_hybs = sorted(set(pheno_tr["Hybrid"].tolist()) & set(geno_idx.keys()))
    tr_rows = [geno_idx[h] for h in tr_hybs]
    X_tr_tmp = X_qc[tr_rows].copy()
    col_means = np.nanmean(X_tr_tmp, axis=0)
    nan_r, nan_c = np.where(np.isnan(X_tr_tmp))
    X_tr_tmp[nan_r, nan_c] = col_means[nan_c]
    pca = PCA(n_components=min(50, X_tr_tmp.shape[1]), random_state=42)
    pca.fit(X_tr_tmp)
    cum_var = np.cumsum(pca.explained_variance_ratio_)

    # Build hybrid_pedigree.parquet
    all_hybs = sorted(set(hybrid_ids.tolist()) | set(pheno_tr["Hybrid"].tolist()) | set(pheno_te["Hybrid"].tolist()))
    ki = pd.read_csv(raw_dir / "Training_data/key_inbreds_G2F_2014-2025.txt", sep="\t", low_memory=False)
    ki["Cultivar"] = ki["Cultivar"].astype(str).str.strip()
    ki = ki.drop_duplicates(subset=["Cultivar"], keep="first")
    ki_lookup = ki.set_index("Cultivar")[["Dataset", "SourceName", "Bioproject"]].to_dict(orient="index")

    ped_rows = []
    geno_set = set(hybrid_ids.tolist())
    for h in all_hybs:
        parts = h.split("/", 1)
        p1 = parts[0].strip() if len(parts) == 2 else h
        p2 = parts[1].strip() if len(parts) == 2 else ""
        info1 = ki_lookup.get(p1, {})
        info2 = ki_lookup.get(p2, {})
        ped_rows.append(
            {
                "Hybrid": str(h),
                "Parent1": str(p1),
                "Parent2": str(p2),
                "has_genotype": bool(h in geno_set),
                "p1_dataset": str(info1.get("Dataset", "")) if info1 else "",
                "p1_source": str(info1.get("SourceName", "")) if info1 else "",
                "p2_dataset": str(info2.get("Dataset", "")) if info2 else "",
                "p2_source": str(info2.get("SourceName", "")) if info2 else "",
            }
        )
    ped_df = pd.DataFrame(ped_rows)
    ped_df.to_parquet(processed_dir / "hybrid_pedigree.parquet", index=False)

    tr_h_set = set(pheno_tr["Hybrid"].tolist())
    te_h_set = set(pheno_te["Hybrid"].tolist())
    audit["genotype"] = {
        "encoding": cfg["genotype"]["encoding"],
        "raw_hybrids": int(n_rows_raw),
        "duplicate_hybrids_dropped": int(dup_count),
        "qc_hybrids": int(len(hybrid_ids)),
        "raw_snps": int(n_snps_raw),
        "qc_snps_retained": int(len(snp_ids_qc)),
        "snps_dropped_missing": int((miss_rate > max_miss).sum()),
        "snps_dropped_maf": int((maf < min_maf).sum()),
        "snps_dropped_zero_var": int((var <= min_var).sum()),
        "global_snp_missing_pct": round(float(np.isnan(X_qc).mean() * 100.0), 3),
        "train_unique_hybrid_coverage_pct": round(len(tr_h_set & geno_set) / len(tr_h_set) * 100.0, 2),
        "test_unique_hybrid_coverage_pct": round(len(te_h_set & geno_set) / len(te_h_set) * 100.0, 2),
        "train_obs_genotype_coverage_pct": round(float(pheno_tr["Hybrid"].isin(geno_set).mean() * 100.0), 2),
        "test_obs_genotype_coverage_pct": round(float(pheno_te["Hybrid"].isin(geno_set).mean() * 100.0), 2),
        "train_only_pca_cumvar_10_25_50": [
            round(float(cum_var[9]), 4),
            round(float(cum_var[24]), 4),
            round(float(cum_var[49]), 4),
        ],
    }
    return geno_set


def clean_weather_daily(
    raw_dir: Path,
    processed_dir: Path,
    cfg: dict,
    all_target_envs: set[str],
    audit: dict,
) -> pd.DataFrame:
    sentinel = float(cfg["weather"]["sentinel_le"])

    w_tr_s = pd.read_csv(raw_dir / "Training_data/4_Training_Weather_Data_2014_2023_seasons_only.csv", low_memory=False)
    w_te_s = pd.read_csv(raw_dir / "Testing_data/4_Testing_Weather_Data_2024_seasons_only.csv", low_memory=False)
    w = pd.concat([w_tr_s, w_te_s], ignore_index=True)
    w["Env"] = w["Env"].astype(str).str.strip()

    # Fallback check against full-year files if any target Env is absent from seasons_only
    covered = set(w["Env"].unique())
    missing_from_seasons = all_target_envs - covered
    fallback_added = []
    if missing_from_seasons:
        w_tr_f = pd.read_csv(raw_dir / "Training_data/4_Training_Weather_Data_2014_2023_full_year.csv", low_memory=False)
        w_te_f = pd.read_csv(raw_dir / "Testing_data/4_Testing_Weather_Data_2024_full_year.csv", low_memory=False)
        w_f = pd.concat([w_tr_f, w_te_f], ignore_index=True)
        w_f["Env"] = w_f["Env"].astype(str).str.strip()
        extra = w_f[w_f["Env"].isin(missing_from_seasons)].copy()
        if len(extra) > 0:
            extra_dt = pd.to_datetime(extra["Date"].astype(str), format="%Y%m%d", errors="coerce")
            extra = extra[(extra_dt.dt.month >= 4) & (extra_dt.dt.month <= 10)]
            fallback_added = sorted(extra["Env"].unique().tolist())
            w = pd.concat([w, extra], ignore_index=True)

    # Replace NASA POWER sentinels (<= -900) with NaN
    num_cols = [c for c in w.columns if c not in ("Env", "Date")]
    sentinel_replaced = 0
    for c in num_cols:
        w[c] = pd.to_numeric(w[c], errors="coerce")
        mask = w[c] <= sentinel
        if mask.any():
            sentinel_replaced += int(mask.sum())
            w.loc[mask, c] = np.nan
        w[c] = w[c].astype("float32")

    w["Date_str"] = w["Date"].astype(str).str.strip()
    w["date"] = pd.to_datetime(w["Date_str"], format="%Y%m%d", errors="coerce")
    w = w.dropna(subset=["Env", "date"]).copy()
    w["day_of_year"] = w["date"].dt.dayofyear.astype("int16")
    w = w.sort_values(["Env", "date"]).drop_duplicates(subset=["Env", "date"], keep="first").reset_index(drop=True)
    w["day_idx"] = w.groupby("Env").cumcount().astype("int16")
    w = w.drop(columns=["Date_str"])

    w.to_parquet(processed_dir / "weather_daily_clean.parquet", index=False)
    audit["weather_daily"] = {
        "rows": int(len(w)),
        "unique_envs": int(w["Env"].nunique()),
        "sentinel_values_replaced": int(sentinel_replaced),
        "fallback_envs_from_full_year": fallback_added,
        "missing_target_envs": sorted(all_target_envs - set(w["Env"].unique())),
    }
    return w


def aggregate_weather_features(w_daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    gdd_base = float(cfg["weather"]["gdd_base_c"])
    gdd_cap = float(cfg["weather"]["gdd_cap_c"])
    kdd_30 = float(cfg["weather"]["kdd_30_c"])
    kdd_34 = float(cfg["weather"]["kdd_34_c"])
    frost_c = float(cfg["weather"]["frost_c"])
    dry_mm = float(cfg["weather"]["dry_precip_mm"])

    rows = []
    for env, grp in w_daily.groupby("Env", sort=True):
        grp = grp.sort_values("day_idx")
        tmax = grp["T2M_MAX"].to_numpy(dtype=np.float64)
        tmin = grp["T2M_MIN"].to_numpy(dtype=np.float64)
        tmean = grp["T2M"].to_numpy(dtype=np.float64)
        rh = grp["RH2M"].to_numpy(dtype=np.float64)
        precip = grp["PRECTOTCORR"].to_numpy(dtype=np.float64)
        sw = grp["ALLSKY_SFC_SW_DWN"].to_numpy(dtype=np.float64)
        ws = grp["WS2M"].to_numpy(dtype=np.float64)
        ps = grp["PS"].to_numpy(dtype=np.float64)
        qv = grp["QV2M"].to_numpy(dtype=np.float64)
        tdew = grp["T2MDEW"].to_numpy(dtype=np.float64)

        tmax_cap = np.clip(tmax, gdd_base, gdd_cap)
        tmin_cap = np.clip(tmin, gdd_base, gdd_cap)
        daily_gdd = np.maximum((tmax_cap + tmin_cap) / 2.0 - gdd_base, 0.0)
        daily_kdd30 = np.maximum(tmax - kdd_30, 0.0)
        daily_kdd34 = np.maximum(tmax - kdd_34, 0.0)
        daily_dtr = tmax - tmin
        daily_vpd = compute_vpd_kpa(tmean, rh)

        def safe_mean(arr: np.ndarray) -> float:
            return float(np.nanmean(arr)) if np.isfinite(arr).any() else float("nan")

        def safe_std(arr: np.ndarray) -> float:
            return float(np.nanstd(arr)) if np.isfinite(arr).sum() > 1 else float("nan")

        def safe_sum(arr: np.ndarray) -> float:
            return float(np.nansum(arr)) if np.isfinite(arr).any() else float("nan")

        def safe_max(arr: np.ndarray) -> float:
            return float(np.nanmax(arr)) if np.isfinite(arr).any() else float("nan")

        def safe_min(arr: np.ndarray) -> float:
            return float(np.nanmin(arr)) if np.isfinite(arr).any() else float("nan")

        valid_p = precip[np.isfinite(precip)]
        dry_frac = float(np.mean(valid_p < dry_mm)) if len(valid_p) > 0 else float("nan")
        valid_tmin = tmin[np.isfinite(tmin)]
        frost_days = float(np.sum(valid_tmin < frost_c)) if len(valid_tmin) > 0 else float("nan")

        rec: dict[str, object] = {
            "Env": str(env),
            "wx_n_days": float(len(grp)),
            "wx_n_valid_temp_days": float(np.isfinite(tmean).sum()),
            "wx_gdd_sum": safe_sum(daily_gdd),
            "wx_kdd30_sum": safe_sum(daily_kdd30),
            "wx_kdd34_sum": safe_sum(daily_kdd34),
            "wx_frost_days": frost_days,
            "wx_tmean_mean": safe_mean(tmean),
            "wx_tmax_mean": safe_mean(tmax),
            "wx_tmax_max": safe_max(tmax),
            "wx_tmin_mean": safe_mean(tmin),
            "wx_tmin_min": safe_min(tmin),
            "wx_dtr_mean": safe_mean(daily_dtr),
            "wx_precip_sum": safe_sum(precip),
            "wx_dry_day_frac": dry_frac,
            "wx_max_consec_dry_days": max_consecutive_dry(precip, dry_mm),
            "wx_rh2m_mean": safe_mean(rh),
            "wx_rh2m_std": safe_std(rh),
            "wx_vpd_mean": safe_mean(daily_vpd),
            "wx_vpd_max": safe_max(daily_vpd),
            "wx_sw_dwn_mean": safe_mean(sw),
            "wx_sw_dwn_sum": safe_sum(sw),
            "wx_ws2m_mean": safe_mean(ws),
            "wx_ps_mean": safe_mean(ps),
            "wx_qv2m_mean": safe_mean(qv),
            "wx_t2mdew_mean": safe_mean(tdew),
        }

        # Split season into 3 equal phenological thirds (early, mid, late)
        n = len(grp)
        b1 = n // 3
        b2 = (2 * n) // 3
        slices = {
            "early": slice(0, b1),
            "mid": slice(b1, b2),
            "late": slice(b2, n),
        }
        for stage, sl in slices.items():
            rec[f"wx_{stage}_tmax_mean"] = safe_mean(tmax[sl])
            rec[f"wx_{stage}_tmin_mean"] = safe_mean(tmin[sl])
            rec[f"wx_{stage}_gdd_sum"] = safe_sum(daily_gdd[sl])
            rec[f"wx_{stage}_kdd30_sum"] = safe_sum(daily_kdd30[sl])
            rec[f"wx_{stage}_precip_sum"] = safe_sum(precip[sl])
            rec[f"wx_{stage}_vpd_mean"] = safe_mean(daily_vpd[sl])
            rec[f"wx_{stage}_rh2m_mean"] = safe_mean(rh[sl])
            rec[f"wx_{stage}_sw_dwn_mean"] = safe_mean(sw[sl])

        rows.append(rec)

    wx_df = pd.DataFrame(rows)
    for c in wx_df.columns:
        if c != "Env":
            wx_df[c] = wx_df[c].astype("float32")
    return wx_df


def build_env_features(
    raw_dir: Path,
    processed_dir: Path,
    cfg: dict,
    trait_loc_map: dict[str, str],
    planting_df: pd.DataFrame,
    wx_agg: pd.DataFrame,
    target_envs: set[str],
    audit: dict,
) -> tuple[pd.DataFrame, set[str], set[str], set[str]]:
    # 1. Meta (Train + Test)
    m_tr = pd.read_csv(raw_dir / "Training_data/2_Training_Meta_Data_2014_2023.csv", low_memory=False)
    m_te = pd.read_csv(raw_dir / "Testing_data/2_Testing_Meta_Data_2024.csv", low_memory=False)
    m_tr["Env"] = m_tr["Env"].astype(str).str.strip()
    m_te["Env"] = m_te["Env"].astype(str).str.strip()

    m_tr = m_tr.merge(planting_df, on="Env", how="left")
    m_tr["Planting_DOY"] = m_tr["Planting_DOY_trait"].astype("float32")
    m_te["Planting_DOY"] = parse_doy(m_te["Date_Planted"])

    shared_meta_cols = [
        "Env",
        "Year",
        "Treatment",
        "Irrigated",
        "Previous_Crop",
        "Weather_Station_Latitude (in decimal numbers NOT DMS)",
        "Weather_Station_Longitude (in decimal numbers NOT DMS)",
        "Latitude_of_Field_Corner_#1 (lower left)",
        "Longitude_of_Field_Corner_#1 (lower left)",
        "Latitude_of_Field_Corner_#2 (lower right)",
        "Longitude_of_Field_Corner_#2 (lower right)",
        "Latitude_of_Field_Corner_#3 (upper right)",
        "Longitude_of_Field_Corner_#3 (upper right)",
        "Latitude_of_Field_Corner_#4 (upper left)",
        "Longitude_of_Field_Corner_#4 (upper left)",
        "Planting_DOY",
    ]
    meta = pd.concat([m_tr[shared_meta_cols], m_te[shared_meta_cols]], ignore_index=True)
    meta = meta.drop_duplicates(subset=["Env"], keep="first").reset_index(drop=True)

    lat_corners = meta[
        [
            "Latitude_of_Field_Corner_#1 (lower left)",
            "Latitude_of_Field_Corner_#2 (lower right)",
            "Latitude_of_Field_Corner_#3 (upper right)",
            "Latitude_of_Field_Corner_#4 (upper left)",
        ]
    ].mean(axis=1)
    lon_corners = meta[
        [
            "Longitude_of_Field_Corner_#1 (lower left)",
            "Longitude_of_Field_Corner_#2 (lower right)",
            "Longitude_of_Field_Corner_#3 (upper right)",
            "Longitude_of_Field_Corner_#4 (upper left)",
        ]
    ].mean(axis=1)

    meta["Latitude"] = (
        meta["Weather_Station_Latitude (in decimal numbers NOT DMS)"]
        .fillna(lat_corners)
        .astype("float32")
    )
    meta["Longitude"] = (
        meta["Weather_Station_Longitude (in decimal numbers NOT DMS)"]
        .fillna(lon_corners)
        .astype("float32")
    )
    meta["Location"] = extract_location(meta["Env"], trait_loc_map)
    meta["State"] = meta["Location"].str[:2].astype(str)
    meta["Year"] = meta["Year"].astype("int32")
    meta["Treatment_clean"] = meta["Treatment"].apply(standardize_treatment).astype(str)
    meta["Irrigated_clean"] = meta["Irrigated"].apply(standardize_irrigated).astype(str)
    meta["Previous_Crop_clean"] = (
        meta["Previous_Crop"]
        .fillna("Unknown")
        .astype(str)
        .str.strip()
        .str.lower()
        .replace({"": "unknown", "nan": "unknown"})
    )

    meta_clean = meta[
        [
            "Env",
            "Year",
            "Location",
            "State",
            "Latitude",
            "Longitude",
            "Treatment_clean",
            "Irrigated_clean",
            "Previous_Crop_clean",
            "Planting_DOY",
        ]
    ].copy()

    # Ensure any target Env missing from Meta still has a base row
    missing_meta_envs = sorted(target_envs - set(meta_clean["Env"]))
    if missing_meta_envs:
        extra_rows = []
        for env in missing_meta_envs:
            loc = trait_loc_map.get(env, env.rsplit("_", 1)[0])
            yr = int(env.rsplit("_", 1)[1])
            extra_rows.append(
                {
                    "Env": env,
                    "Year": np.int32(yr),
                    "Location": loc,
                    "State": loc[:2],
                    "Latitude": np.float32(np.nan),
                    "Longitude": np.float32(np.nan),
                    "Treatment_clean": "Unknown",
                    "Irrigated_clean": "Unknown",
                    "Previous_Crop_clean": "unknown",
                    "Planting_DOY": np.float32(np.nan),
                }
            )
        meta_clean = pd.concat([meta_clean, pd.DataFrame(extra_rows)], ignore_index=True)

    # 2. Soil (Train + Test, aggregate multiple cores per Env by mean)
    s_tr = pd.read_csv(raw_dir / "Training_data/3_Training_Soil_Data_2015_2023.csv", low_memory=False)
    s_te = pd.read_csv(raw_dir / "Testing_data/3_Testing_Soil_Data_2024.csv", low_memory=False)
    s_tr["Env"] = s_tr["Env"].astype(str).str.strip()
    s_te["Env"] = s_te["Env"].astype(str).str.strip()

    non_feature_soil = {"Year", "Env", "LabID", "Date Received", "Date Reported", "Texture", "Comments"}
    shared_soil_cols = sorted((set(s_tr.columns) & set(s_te.columns)) - non_feature_soil)
    soil = pd.concat([s_tr[["Env"] + shared_soil_cols], s_te[["Env"] + shared_soil_cols]], ignore_index=True)
    for c in shared_soil_cols:
        soil[c] = pd.to_numeric(soil[c], errors="coerce")
    soil_agg = soil.groupby("Env", as_index=False)[shared_soil_cols].mean()
    soil_rename = {c: f"soil_{sanitize_col(c)}" for c in shared_soil_cols}
    soil_agg = soil_agg.rename(columns=soil_rename)
    for c in soil_rename.values():
        soil_agg[c] = soil_agg[c].astype("float32")
    soil_envs = set(soil_agg["Env"].tolist())

    # 3. EC (Train + Test, exact intersection & non-constant in train)
    ec_tr = pd.read_csv(raw_dir / "Training_data/6_Training_EC_Data_2014_2023.csv", low_memory=False)
    ec_te = pd.read_csv(raw_dir / "Testing_data/6_Testing_EC_Data_2024.csv", low_memory=False)
    ec_tr["Env"] = ec_tr["Env"].astype(str).str.strip()
    ec_te["Env"] = ec_te["Env"].astype(str).str.strip()

    shared_ec_cols = sorted((set(ec_tr.columns) & set(ec_te.columns)) - {"Env"})
    non_const_ec = [c for c in shared_ec_cols if ec_tr[c].nunique(dropna=True) > 1]
    ec = pd.concat([ec_tr[["Env"] + non_const_ec], ec_te[["Env"] + non_const_ec]], ignore_index=True)
    ec = ec.drop_duplicates(subset=["Env"], keep="first")
    ec_rename = {c: f"ec_{sanitize_col(c)}" for c in non_const_ec}
    ec = ec.rename(columns=ec_rename)
    for c in ec_rename.values():
        ec[c] = pd.to_numeric(ec[c], errors="coerce").astype("float32")
    ec_envs = set(ec["Env"].tolist())

    wx_envs = set(wx_agg["Env"].tolist())

    # Merge all Env modalities (preserve NaNs; no global imputation)
    env_df = (
        meta_clean
        .merge(wx_agg, on="Env", how="left")
        .merge(soil_agg, on="Env", how="left")
        .merge(ec, on="Env", how="left")
        .sort_values(["Year", "Env"])
        .reset_index(drop=True)
        .copy()
    )
    flags_df = pd.DataFrame(
        {
            "has_weather": env_df["Env"].isin(wx_envs),
            "has_soil": env_df["Env"].isin(soil_envs),
            "has_ec": env_df["Env"].isin(ec_envs),
        },
        index=env_df.index,
    )
    env_df = pd.concat([env_df, flags_df], axis=1)

    env_df.to_parquet(processed_dir / "env_features_clean.parquet", index=False)

    wx_cols = [c for c in env_df.columns if c.startswith("wx_")]
    soil_cols_out = [c for c in env_df.columns if c.startswith("soil_")]
    ec_cols_out = [c for c in env_df.columns if c.startswith("ec_")]

    audit["env_features"] = {
        "total_envs": int(len(env_df)),
        "target_envs_covered": f"{len(target_envs & set(env_df['Env']))}/{len(target_envs)}",
        "n_wx_features": len(wx_cols),
        "n_soil_features": len(soil_cols_out),
        "n_ec_features": len(ec_cols_out),
        "env_missing_weather": sorted(target_envs - wx_envs),
        "env_missing_soil_count": int(len(target_envs - soil_envs)),
        "env_missing_ec_count": int(len(target_envs - ec_envs)),
        "lat_lon_missing_in_target_envs": int(env_df[env_df["Env"].isin(target_envs)]["Latitude"].isna().sum()),
        "planting_doy_missing_in_target_envs": int(env_df[env_df["Env"].isin(target_envs)]["Planting_DOY"].isna().sum()),
    }
    return env_df, wx_envs, soil_envs, ec_envs


def add_availability_flags(
    df: pd.DataFrame,
    geno_set: set[str],
    wx_envs: set[str],
    soil_envs: set[str],
    ec_envs: set[str],
) -> pd.DataFrame:
    out = df.copy()
    out["has_genotype"] = out["Hybrid"].isin(geno_set)
    out["has_weather"] = out["Env"].isin(wx_envs)
    out["has_soil"] = out["Env"].isin(soil_envs)
    out["has_ec"] = out["Env"].isin(ec_envs)
    return out


def build_splits(
    pheno_tr: pd.DataFrame,
    pheno_te: pd.DataFrame,
    splits_dir: Path,
    cfg: dict,
    audit: dict,
) -> None:
    # 1. LOYO (Leave-One-Year-Out) on 2014-2023
    loyo = pheno_tr.copy()
    loyo["fold_year"] = loyo["Year"].astype("int32")

    year_hybrids = loyo.groupby("Year")["Hybrid"].apply(set).to_dict()
    year_locs = loyo.groupby("Year")["Location"].apply(set).to_dict()
    all_years = sorted(year_hybrids.keys())

    other_hybrids_by_year = {
        yr: set().union(*(year_hybrids[y] for y in all_years if y != yr))
        for yr in all_years
    }
    other_locs_by_year = {
        yr: set().union(*(year_locs[y] for y in all_years if y != yr))
        for yr in all_years
    }

    loyo["is_seen_hybrid"] = [
        h in other_hybrids_by_year[y] for h, y in zip(loyo["Hybrid"], loyo["fold_year"])
    ]
    loyo["is_seen_location"] = [
        loc in other_locs_by_year[y] for loc, y in zip(loyo["Location"], loyo["fold_year"])
    ]
    loyo["cv_regime"] = np.where(loyo["is_seen_hybrid"], "CV0_seenG_newE", "CV00_newG_newE")
    loyo.to_parquet(splits_dir / "loyo_splits.parquet", index=False)

    # 2. LOLO (Leave-One-Location-Out 5-fold GroupKFold grouped strictly by Location)
    n_splits = int(cfg["splits"]["lolo_n_splits"])
    gkf = GroupKFold(n_splits=n_splits)
    lolo = pheno_tr.copy()
    fold_ids = np.empty(len(lolo), dtype=np.int32)
    for fold_idx, (_, val_idx) in enumerate(gkf.split(lolo, groups=lolo["Location"])):
        fold_ids[val_idx] = fold_idx
    lolo["fold_id"] = fold_ids

    fold_hybrids = lolo.groupby("fold_id")["Hybrid"].apply(set).to_dict()
    other_hybrids_by_fold = {
        k: set().union(*(fold_hybrids[j] for j in range(n_splits) if j != k))
        for k in range(n_splits)
    }
    lolo["is_seen_hybrid"] = [
        h in other_hybrids_by_fold[k] for h, k in zip(lolo["Hybrid"], lolo["fold_id"])
    ]
    lolo["cv_regime"] = np.where(lolo["is_seen_hybrid"], "CV0_seenG_newE", "CV00_newG_newE")
    lolo.to_parquet(splits_dir / "lolo_splits.parquet", index=False)

    # 3. Prospective 2024 tags
    tr_hybrids = set(pheno_tr["Hybrid"].tolist())
    tr_locs = set(pheno_tr["Location"].tolist())
    prosp = pheno_te.copy()
    prosp["is_seen_hybrid"] = prosp["Hybrid"].isin(tr_hybrids)
    prosp["is_seen_location"] = prosp["Location"].isin(tr_locs)
    prosp["cv_regime"] = np.where(prosp["is_seen_hybrid"], "CV0_seenG_newE", "CV00_newG_newE")
    prosp.to_parquet(splits_dir / "prospective_2024_tags.parquet", index=False)

    audit["splits"] = {
        "loyo_rows": int(len(loyo)),
        "loyo_folds": [int(y) for y in all_years],
        "loyo_cv_regime_counts": loyo["cv_regime"].value_counts().to_dict(),
        "lolo_rows": int(len(lolo)),
        "lolo_fold_sizes": {int(k): int(v) for k, v in lolo["fold_id"].value_counts().sort_index().items()},
        "lolo_cv_regime_counts": lolo["cv_regime"].value_counts().to_dict(),
        "prospective_2024_rows": int(len(prosp)),
        "prospective_2024_cv_regime_counts": prosp["cv_regime"].value_counts().to_dict(),
        "prospective_2024_seen_location_count": int(prosp["is_seen_location"].sum()),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Prepare cleaned G2F 2024 Maize GxE datasets and splits.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/data_config.yaml",
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    raw_dir = Path(cfg["paths"]["raw_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    splits_dir = Path(cfg["paths"]["splits_dir"])
    processed_dir.mkdir(parents=True, exist_ok=True)
    splits_dir.mkdir(parents=True, exist_ok=True)

    audit: dict = {}

    print("[1/5] Cleaning phenotypes & separating auxiliary harvest traits...")
    pheno_tr, pheno_te, aux_df, trait_loc_map, planting_df = clean_phenotypes(raw_dir, cfg, audit)
    aux_df.to_parquet(processed_dir / "aux_harvest_traits_train.parquet", index=False)

    print("[2/5] Running Genotype QC & building pedigree table...")
    geno_set = clean_genotype(raw_dir, processed_dir, cfg, pheno_tr, pheno_te, audit)

    print("[3/5] Cleaning daily weather & replacing NASA POWER sentinels...")
    target_envs = set(pheno_tr["Env"].tolist()) | set(pheno_te["Env"].tolist())
    w_daily = clean_weather_daily(raw_dir, processed_dir, cfg, target_envs, audit)

    print("[4/5] Aggregating agronomic weather, soil, EC, and metadata per Env...")
    wx_agg = aggregate_weather_features(w_daily, cfg)
    _, wx_envs, soil_envs, ec_envs = build_env_features(
        raw_dir, processed_dir, cfg, trait_loc_map, planting_df, wx_agg, target_envs, audit
    )

    pheno_tr = add_availability_flags(pheno_tr, geno_set, wx_envs, soil_envs, ec_envs)
    pheno_te = add_availability_flags(pheno_te, geno_set, wx_envs, soil_envs, ec_envs)
    pheno_tr.to_parquet(processed_dir / "phenotypes_train_2014_2023.parquet", index=False)
    pheno_te.to_parquet(processed_dir / "phenotypes_test_2024.parquet", index=False)

    pheno_all = pd.concat(
        [
            pheno_tr.assign(dataset_split="train_2014_2023"),
            pheno_te.assign(dataset_split="test_2024"),
        ],
        ignore_index=True,
    )
    pheno_all.to_parquet(processed_dir / "phenotypes_all.parquet", index=False)

    print("[5/5] Building leakage-free LOYO, LOLO, and prospective 2024 splits...")
    build_splits(pheno_tr, pheno_te, splits_dir, cfg, audit)

    audit_path = processed_dir / "data_audit_report.json"
    audit_path.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(f"Done! Audit report written to {audit_path}")
    print(json.dumps(audit, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
