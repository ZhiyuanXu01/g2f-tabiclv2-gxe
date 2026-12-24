"""Automated verification suite for G2F 2024 Maize GxE cleaned data and splits."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]
RAW_DIR = _ROOT / "data/raw"
PROCESSED_DIR = _ROOT / "data/processed"
SPLITS_DIR = PROCESSED_DIR / "splits"

EXPECTED_RAW_FILES = [
    "readme.txt",
    "COMPETITION_DATA_README.docx",
    "Training_data/1_Training_Trait_Data_2014_2023.csv",
    "Training_data/2_Training_Meta_Data_2014_2023.csv",
    "Training_data/3_Training_Soil_Data_2015_2023.csv",
    "Training_data/4_Training_Weather_Data_2014_2023_full_year.csv",
    "Training_data/4_Training_Weather_Data_2014_2023_seasons_only.csv",
    "Training_data/5_Genotype_Data_All_2014_2025_Hybrids_numerical.txt",
    "Training_data/5_Genotype_Data_All_2014_2025_Hybrids.vcf",
    "Training_data/6_Training_EC_Data_2014_2023.csv",
    "Training_data/key_inbreds_G2F_2014-2025.txt",
    "Testing_data/1_Submission_Template_2024.csv",
    "Testing_data/2_Testing_Meta_Data_2024.csv",
    "Testing_data/3_Testing_Soil_Data_2024.csv",
    "Testing_data/4_Testing_Weather_Data_2024_full_year.csv",
    "Testing_data/4_Testing_Weather_Data_2024_seasons_only.csv",
    "Testing_data/6_Testing_EC_Data_2024.csv",
    "Testing_data/7_Testing_Observed_Values.csv",
]

FORBIDDEN_HARVEST_COLS = {
    "Stand_Count_plants",
    "Pollen_DAP_days",
    "Silk_DAP_days",
    "Plant_Height_cm",
    "Ear_Height_cm",
    "Root_Lodging_plants",
    "Stalk_Lodging_plants",
    "Grain_Moisture",
    "Twt_kg_m3",
    "Date_Harvested",
    "Harvest_DOY",
    "Season_Length_Days",
}


def test_raw_files_present_and_not_html() -> None:
    assert len(EXPECTED_RAW_FILES) == 18
    for rel in EXPECTED_RAW_FILES:
        p = RAW_DIR / rel
        assert p.exists(), f"Missing raw file: {p}"
        assert p.stat().st_size > 0, f"Empty raw file: {p}"
        with p.open("rb") as f:
            head = f.read(512).lower()
        assert b"<!doctype html" not in head, f"Turnstile HTML found in {p}"
        assert b"unblock me" not in head, f"Turnstile unblock page found in {p}"


def test_phenotypes_clean_and_disjoint() -> None:
    tr = pd.read_parquet(PROCESSED_DIR / "phenotypes_train_2014_2023.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "phenotypes_test_2024.parquet")
    all_df = pd.read_parquet(PROCESSED_DIR / "phenotypes_all.parquet")

    for name, df in [("train", tr), ("test", te)]:
        assert len(df) > 0, f"{name} is empty"
        assert df["Yield_Mg_ha"].isna().sum() == 0, f"{name} has NaN yield"
        assert (df["Yield_Mg_ha"] > 0).all(), f"{name} has non-positive yield"
        assert (df["Yield_Mg_ha"] <= 30.0).all(), f"{name} exceeds yield cap"
        assert df.duplicated(subset=["Env", "Hybrid"]).sum() == 0, f"{name} has duplicate (Env, Hybrid)"

    tr_years = set(tr["Year"].unique().tolist())
    te_years = set(te["Year"].unique().tolist())
    assert tr_years == set(range(2014, 2024))
    assert te_years == {2024}
    assert tr_years.isdisjoint(te_years)
    assert len(all_df) == len(tr) + len(te)


def test_no_harvest_time_leakage_columns() -> None:
    tr = pd.read_parquet(PROCESSED_DIR / "phenotypes_train_2014_2023.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "phenotypes_test_2024.parquet")
    env = pd.read_parquet(PROCESSED_DIR / "env_features_clean.parquet")
    aux = pd.read_parquet(PROCESSED_DIR / "aux_harvest_traits_train.parquet")

    assert len(aux) > 0
    for df_name, cols in [
        ("pheno_train", set(tr.columns)),
        ("pheno_test", set(te.columns)),
        ("env_features", set(env.columns)),
    ]:
        overlap = cols & FORBIDDEN_HARVEST_COLS
        assert not overlap, f"Forbidden harvest-time cols in {df_name}: {overlap}"


def test_env_coverage_and_no_weather_sentinels() -> None:
    all_df = pd.read_parquet(PROCESSED_DIR / "phenotypes_all.parquet")
    env_df = pd.read_parquet(PROCESSED_DIR / "env_features_clean.parquet")
    wx_daily = pd.read_parquet(PROCESSED_DIR / "weather_daily_clean.parquet")

    assert env_df["Env"].duplicated().sum() == 0
    missing_envs = set(all_df["Env"].astype(str)) - set(env_df["Env"].astype(str))
    assert not missing_envs, f"Phenotype Envs missing from env_features_clean: {missing_envs}"

    for name, df in [("wx_daily", wx_daily), ("env_features", env_df)]:
        num = df.select_dtypes(include=[np.number])
        for c in num.columns:
            vals = num[c].dropna()
            if len(vals) > 0:
                assert (vals > -900.0).all(), f"Sentinel <= -900 found in {name}.{c}"


def test_genotype_qc_and_flags() -> None:
    tr = pd.read_parquet(PROCESSED_DIR / "phenotypes_train_2014_2023.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "phenotypes_test_2024.parquet")
    geno = np.load(PROCESSED_DIR / "genotype_qc.npz", allow_pickle=False)

    X_snp = geno["X_snp"]
    hybrid_ids = geno["hybrid_ids"]
    snp_ids = geno["snp_ids"]
    maf = geno["maf"]
    miss = geno["snp_missing_rate"]

    assert X_snp.shape == (len(hybrid_ids), len(snp_ids))
    assert len(hybrid_ids) == len(set(hybrid_ids.tolist()))
    assert (miss <= 0.20 + 1e-6).all()
    assert (maf >= 0.01 - 1e-6).all()

    valid_vals = X_snp[~np.isnan(X_snp)]
    assert np.isin(valid_vals, [0.0, 0.5, 1.0]).all()

    geno_set = set(hybrid_ids.tolist())
    assert (tr["has_genotype"] == tr["Hybrid"].astype(str).isin(geno_set)).all()
    assert (te["has_genotype"] == te["Hybrid"].astype(str).isin(geno_set)).all()


def test_splits_integrity_and_no_leakage() -> None:
    tr = pd.read_parquet(PROCESSED_DIR / "phenotypes_train_2014_2023.parquet")
    te = pd.read_parquet(PROCESSED_DIR / "phenotypes_test_2024.parquet")
    loyo = pd.read_parquet(SPLITS_DIR / "loyo_splits.parquet")
    lolo = pd.read_parquet(SPLITS_DIR / "lolo_splits.parquet")
    prosp = pd.read_parquet(SPLITS_DIR / "prospective_2024_tags.parquet")

    valid_regimes = {"CV0_seenG_newE", "CV00_newG_newE"}

    # LOYO checks
    assert len(loyo) == len(tr)
    assert set(loyo["cv_regime"].unique()).issubset(valid_regimes)
    for yr in sorted(loyo["fold_year"].unique().tolist()):
        test_mask = loyo["fold_year"] == yr
        train_mask = ~test_mask
        assert set(loyo.loc[test_mask, "Year"]) == {yr}
        assert yr not in set(loyo.loc[train_mask, "Year"])
        train_hybs = set(loyo.loc[train_mask, "Hybrid"].astype(str))
        expected_seen = loyo.loc[test_mask, "Hybrid"].astype(str).isin(train_hybs)
        expected_regime = np.where(expected_seen, "CV0_seenG_newE", "CV00_newG_newE")
        assert (loyo.loc[test_mask, "cv_regime"].to_numpy() == expected_regime).all()

    # LOLO checks
    assert len(lolo) == len(tr)
    assert set(lolo["cv_regime"].unique()).issubset(valid_regimes)
    for fold_id in sorted(lolo["fold_id"].unique().tolist()):
        test_mask = lolo["fold_id"] == fold_id
        train_mask = ~test_mask
        tr_locs = set(lolo.loc[train_mask, "Location"].astype(str))
        te_locs = set(lolo.loc[test_mask, "Location"].astype(str))
        assert tr_locs.isdisjoint(te_locs), f"LOLO fold {fold_id} leaked locations: {tr_locs & te_locs}"
        train_hybs = set(lolo.loc[train_mask, "Hybrid"].astype(str))
        expected_seen = lolo.loc[test_mask, "Hybrid"].astype(str).isin(train_hybs)
        expected_regime = np.where(expected_seen, "CV0_seenG_newE", "CV00_newG_newE")
        assert (lolo.loc[test_mask, "cv_regime"].to_numpy() == expected_regime).all()

    # Prospective 2024 checks
    assert len(prosp) == len(te)
    assert set(prosp["cv_regime"].unique()).issubset(valid_regimes)
    tr_hybs = set(tr["Hybrid"].astype(str))
    expected_2024_seen = prosp["Hybrid"].astype(str).isin(tr_hybs)
    assert (prosp["is_seen_hybrid"].to_numpy() == expected_2024_seen.to_numpy()).all()

    # Audit report exists and parses cleanly
    audit = json.loads((PROCESSED_DIR / "data_audit_report.json").read_text(encoding="utf-8"))
    assert audit["phenotypes"]["train_agg_env_hybrid_rows"] == len(tr)
    assert audit["phenotypes"]["test_clean_rows"] == len(te)
