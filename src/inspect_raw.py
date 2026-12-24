"""Inspect raw G2F 2024 competition files and dump concise schema summary."""

from __future__ import annotations

import json
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

RAW_DIR = Path(__file__).resolve().parents[1] / "data/raw"


def extract_docx_text(docx_path: Path) -> str:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    with zipfile.ZipFile(docx_path) as zf:
        xml_bytes = zf.read("word/document.xml")
    root = ET.fromstring(xml_bytes)
    paragraphs: list[str] = []
    for p in root.findall(".//w:p", ns):
        texts = [t.text for t in p.findall(".//w:t", ns) if t.text]
        line = "".join(texts).strip()
        if line:
            paragraphs.append(line)
    return "\n".join(paragraphs)


def summarize_dataframe(df: pd.DataFrame, max_cols_detail: int = 40) -> dict:
    cols = list(df.columns)
    dtypes = {c: str(df[c].dtype) for c in cols}
    missing_pct = {c: round(float(df[c].isna().mean() * 100.0), 3) for c in cols}

    num_stats: dict[str, dict] = {}
    num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
    for c in num_cols[:max_cols_detail]:
        s = df[c].dropna()
        if len(s) == 0:
            num_stats[c] = {"count": 0}
        else:
            num_stats[c] = {
                "count": int(len(s)),
                "min": float(s.min()),
                "p01": float(s.quantile(0.01)),
                "p50": float(s.quantile(0.50)),
                "p99": float(s.quantile(0.99)),
                "max": float(s.max()),
            }
    return {
        "shape": [int(df.shape[0]), int(df.shape[1])],
        "columns": cols if len(cols) <= 60 else cols[:30] + ["..."] + cols[-10:],
        "n_columns": len(cols),
        "dtypes": dtypes if len(cols) <= 60 else {k: dtypes[k] for k in cols[:20]},
        "missing_pct_nonzero": {k: v for k, v in missing_pct.items() if v > 0},
        "numeric_stats": num_stats,
    }


def inspect_phenotypes(train_df: pd.DataFrame, test_df: pd.DataFrame) -> dict:
    out: dict[str, dict] = {}
    for name, df in [("train", train_df), ("test", test_df)]:
        env_col = "Env" if "Env" in df.columns else df.columns[0]
        hyb_col = "Hybrid" if "Hybrid" in df.columns else None
        y_col = "Yield_Mg_ha" if "Yield_Mg_ha" in df.columns else None
        info: dict = {
            "rows": int(len(df)),
            "unique_env": int(df[env_col].astype(str).str.strip().nunique()),
            "unique_hybrid": int(df[hyb_col].astype(str).str.strip().nunique()) if hyb_col else None,
            "dup_env_hybrid": int(
                df.assign(_e=df[env_col].astype(str).str.strip(), _h=df[hyb_col].astype(str).str.strip())
                .duplicated(subset=["_e", "_h"])
                .sum()
            )
            if hyb_col
            else None,
            "years": sorted(df["Year"].dropna().unique().tolist()) if "Year" in df.columns else None,
        }
        if y_col:
            y = pd.to_numeric(df[y_col], errors="coerce")
            y_valid = y.dropna()
            info["yield"] = {
                "nan_count": int(y.isna().sum()),
                "le_zero_count": int((y_valid <= 0).sum()),
                "gt_25_count": int((y_valid > 25).sum()),
                "gt_30_count": int((y_valid > 30).sum()),
                "min": float(y_valid.min()),
                "p01": float(y_valid.quantile(0.01)),
                "p50": float(y_valid.quantile(0.50)),
                "p99": float(y_valid.quantile(0.99)),
                "max": float(y_valid.max()),
            }
        out[name] = info
    return out


def inspect_genotype_file(geno_path: Path, train_hybrids: set[str], test_hybrids: set[str]) -> dict:
    with geno_path.open("r", encoding="utf-8", errors="replace") as f:
        header_line = f.readline().rstrip("\r\n")
        line1 = f.readline().rstrip("\r\n")
        line2 = f.readline().rstrip("\r\n")

    sep = "\t" if "\t" in header_line else ","
    header_cols = header_line.split(sep)
    row1_cols = line1.split(sep)
    row2_cols = line2.split(sep)

    # Count total lines and collect first column values (or check orientation)
    row_ids: list[str] = []
    unique_tokens: set[str] = set()
    with geno_path.open("r", encoding="utf-8", errors="replace") as f:
        _ = f.readline()
        for idx, line in enumerate(f):
            parts = line.rstrip("\r\n").split(sep)
            row_ids.append(parts[0].strip())
            if idx < 25:
                for tok in parts[1:200]:
                    unique_tokens.add(tok.strip())

    # Heuristic orientation check against phenotype hybrid IDs
    col_set = {c.strip() for c in header_cols[1:]}
    row_set = set(row_ids)
    train_match_rows = len(train_hybrids & row_set)
    train_match_cols = len(train_hybrids & col_set)
    test_match_rows = len(test_hybrids & row_set)
    test_match_cols = len(test_hybrids & col_set)

    return {
        "delimiter": repr(sep),
        "n_data_rows": len(row_ids),
        "n_header_cols": len(header_cols),
        "header_first_10": header_cols[:10],
        "row1_first_10": row1_cols[:10],
        "row2_first_10": row2_cols[:10],
        "sample_value_tokens_first25x200": sorted(unique_tokens)[:30],
        "orientation_hint": "hybrids_as_rows" if train_match_rows >= train_match_cols else "hybrids_as_cols",
        "train_hybrid_overlap_rows": f"{train_match_rows}/{len(train_hybrids)}",
        "train_hybrid_overlap_cols": f"{train_match_cols}/{len(train_hybrids)}",
        "test_hybrid_overlap_rows": f"{test_match_rows}/{len(test_hybrids)}",
        "test_hybrid_overlap_cols": f"{test_match_cols}/{len(test_hybrids)}",
        "duplicate_row_ids": len(row_ids) - len(row_set),
    }


def main() -> None:
    docx_path = RAW_DIR / "COMPETITION_DATA_README.docx"
    readme_docx_text = extract_docx_text(docx_path)
    (RAW_DIR / "COMPETITION_DATA_README_extracted.txt").write_text(
        readme_docx_text, encoding="utf-8"
    )
    print("=== COMPETITION_DATA_README.docx (first 4000 chars) ===")
    print(readme_docx_text[:4000])
    if len(readme_docx_text) > 4000:
        print(f"\n... [truncated; full {len(readme_docx_text)} chars saved to COMPETITION_DATA_README_extracted.txt]")

    csv_files = sorted(
        list((RAW_DIR / "Training_data").glob("*.csv"))
        + list((RAW_DIR / "Testing_data").glob("*.csv"))
    )
    csv_summaries: dict[str, dict] = {}
    dfs: dict[str, pd.DataFrame] = {}
    for p in csv_files:
        rel = str(p.relative_to(RAW_DIR)).replace("\\", "/")
        df = pd.read_csv(p, low_memory=False)
        dfs[rel] = df
        csv_summaries[rel] = summarize_dataframe(df)
        print(f"\n--- {rel}: shape={df.shape} ---")
        print("  cols:", csv_summaries[rel]["columns"])
        if csv_summaries[rel]["missing_pct_nonzero"]:
            top_miss = sorted(
                csv_summaries[rel]["missing_pct_nonzero"].items(),
                key=lambda x: -x[1],
            )[:12]
            print("  top missing%:", top_miss)

    # Compare paired Training vs Testing columns
    pairs = [
        ("Training_data/2_Training_Meta_Data_2014_2023.csv", "Testing_data/2_Testing_Meta_Data_2024.csv"),
        ("Training_data/3_Training_Soil_Data_2015_2023.csv", "Testing_data/3_Testing_Soil_Data_2024.csv"),
        ("Training_data/4_Training_Weather_Data_2014_2023_seasons_only.csv", "Testing_data/4_Testing_Weather_Data_2024_seasons_only.csv"),
        ("Training_data/4_Training_Weather_Data_2014_2023_full_year.csv", "Testing_data/4_Testing_Weather_Data_2024_full_year.csv"),
        ("Training_data/6_Training_EC_Data_2014_2023.csv", "Testing_data/6_Testing_EC_Data_2024.csv"),
    ]
    col_diffs: dict[str, dict] = {}
    print("\n=== Paired Train vs Test Column Diffs ===")
    for tr_k, te_k in pairs:
        tr_cols = set(dfs[tr_k].columns)
        te_cols = set(dfs[te_k].columns)
        diff = {
            "only_in_train": sorted(tr_cols - te_cols),
            "only_in_test": sorted(te_cols - tr_cols),
            "shared_count": len(tr_cols & te_cols),
        }
        col_diffs[f"{tr_k}__vs__{te_k}"] = diff
        print(f"  {tr_k.split('/')[-1]} vs {te_k.split('/')[-1]}: shared={diff['shared_count']}, only_train={diff['only_in_train'][:10]}, only_test={diff['only_in_test'][:10]}")

    train_pheno = dfs["Training_data/1_Training_Trait_Data_2014_2023.csv"]
    test_pheno = dfs["Testing_data/7_Testing_Observed_Values.csv"]
    pheno_summary = inspect_phenotypes(train_pheno, test_pheno)
    print("\n=== Phenotype Summary ===")
    print(json.dumps(pheno_summary, indent=2))

    train_hybrids = set(train_pheno["Hybrid"].dropna().astype(str).str.strip())
    test_hybrids = set(test_pheno["Hybrid"].dropna().astype(str).str.strip())
    geno_summary = inspect_genotype_file(
        RAW_DIR / "Training_data/5_Genotype_Data_All_2014_2025_Hybrids_numerical.txt",
        train_hybrids,
        test_hybrids,
    )
    print("\n=== Genotype Numerical File Summary ===")
    print(json.dumps(geno_summary, indent=2))

    # Inspect key_inbreds file
    key_inbreds_path = RAW_DIR / "Training_data/key_inbreds_G2F_2014-2025.txt"
    with key_inbreds_path.open("r", encoding="utf-8", errors="replace") as f:
        key_inbreds_head = [f.readline().rstrip("\r\n") for _ in range(10)]
    print("\n=== key_inbreds_G2F_2014-2025.txt head ===")
    for ln in key_inbreds_head:
        if ln:
            print(" ", ln)

    # Weather sentinel and Env coverage checks
    train_envs = set(train_pheno["Env"].dropna().astype(str).str.strip())
    test_envs = set(test_pheno["Env"].dropna().astype(str).str.strip())

    wx_tr_s = dfs["Training_data/4_Training_Weather_Data_2014_2023_seasons_only.csv"]
    wx_tr_f = dfs["Training_data/4_Training_Weather_Data_2014_2023_full_year.csv"]
    wx_te_s = dfs["Testing_data/4_Testing_Weather_Data_2024_seasons_only.csv"]
    wx_te_f = dfs["Testing_data/4_Testing_Weather_Data_2024_full_year.csv"]

    def wx_check(df: pd.DataFrame, target_envs: set[str]) -> dict:
        envs = set(df["Env"].dropna().astype(str).str.strip()) if "Env" in df.columns else set()
        num = df.select_dtypes(include=[np.number])
        sentinel_counts = {c: int((num[c] <= -900).sum()) for c in num.columns if (num[c] <= -900).any()}
        date_cols = [c for c in df.columns if "date" in c.lower()]
        date_sample = df[date_cols[0]].head(3).tolist() if date_cols else []
        return {
            "n_envs": len(envs),
            "target_envs_covered": f"{len(target_envs & envs)}/{len(target_envs)}",
            "missing_target_envs": sorted(target_envs - envs),
            "sentinel_le_-900": sentinel_counts,
            "date_cols": date_cols,
            "date_sample": date_sample,
        }

    wx_summary = {
        "train_seasons_only": wx_check(wx_tr_s, train_envs),
        "train_full_year": wx_check(wx_tr_f, train_envs),
        "test_seasons_only": wx_check(wx_te_s, test_envs),
        "test_full_year": wx_check(wx_te_f, test_envs),
        "train_soil_envs": f"{len(train_envs & set(dfs['Training_data/3_Training_Soil_Data_2015_2023.csv']['Env'].astype(str).str.strip()))}/{len(train_envs)}",
        "test_soil_envs": f"{len(test_envs & set(dfs['Testing_data/3_Testing_Soil_Data_2024.csv']['Env'].astype(str).str.strip()))}/{len(test_envs)}",
        "train_ec_envs": f"{len(train_envs & set(dfs['Training_data/6_Training_EC_Data_2014_2023.csv']['Env'].astype(str).str.strip()))}/{len(train_envs)}",
        "test_ec_envs": f"{len(test_envs & set(dfs['Testing_data/6_Testing_EC_Data_2024.csv']['Env'].astype(str).str.strip()))}/{len(test_envs)}",
    }
    print("\n=== Weather & Env Coverage Summary ===")
    print(json.dumps(wx_summary, indent=2))

    summary = {
        "csv_summaries": csv_summaries,
        "column_diffs": col_diffs,
        "phenotypes": pheno_summary,
        "genotype_numerical": geno_summary,
        "key_inbreds_head": key_inbreds_head,
        "weather_and_coverage": wx_summary,
    }
    out_path = RAW_DIR / "raw_schema_summary.json"
    out_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved full summary to {out_path}")


if __name__ == "__main__":
    main()
