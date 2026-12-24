"""Context-Length x Model-Fusion Sweet-Spot Sweep (1K..108K + 3K Retrieval) with Two-Stage Orthogonal Stacking."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from src.features import G2FDataStore
from src.metrics import evaluate_predictions
from src.run_fusion_benchmark import _combine_ortho, _fit_ortho_simplex_weights

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_SOURCES: dict[str, tuple[str, str]] = {
    "egblup": ("baselines", "egblup"),
    "lightgbm": ("baselines", "lightgbm"),
    "catboost": ("baselines", "catboost"),
    "mlp": ("baselines", "mlp"),
    "retr_3k": ("tabfm", "ortho_neural_tabicl"),
    "mm_1k": ("long_context_1k", "tabicl_multimodal_ortho"),
    "mm_3k": ("long_context_3k", "tabicl_multimodal_ortho"),
    "mm_10k": ("long_context_10k", "tabicl_multimodal_ortho"),
    "mm_25k": ("long_context_25k", "tabicl_multimodal_ortho"),
    "mm_50k": ("long_context_50k", "tabicl_multimodal_ortho"),
    "mm_108k": ("long_context", "tabicl_multimodal_ortho"),
    "ts_1k": ("long_context_1k", "tabicl_twostage_ortho"),
    "ts_3k": ("long_context_3k", "tabicl_twostage_ortho"),
    "ts_10k": ("long_context_10k", "tabicl_twostage_ortho"),
    "ts_25k": ("long_context_25k", "tabicl_twostage_ortho"),
    "ts_50k": ("long_context_50k", "tabicl_twostage_ortho"),
    "ts_108k": ("long_context", "tabicl_twostage_ortho"),
}

PART1_SOURCES: list[tuple[str, str, str, int]] = [
    ("mm_1k", "multimodal_ortho", "1k", 1000),
    ("mm_3k", "multimodal_ortho", "3k", 3000),
    ("retr_3k", "retrieval_3k", "3k_retr", 3000),
    ("mm_10k", "multimodal_ortho", "10k", 10000),
    ("mm_25k", "multimodal_ortho", "25k", 25000),
    ("mm_50k", "multimodal_ortho", "50k", 50000),
    ("mm_108k", "multimodal_ortho", "108k", 107941),
    ("ts_1k", "twostage_ortho", "1k", 1000),
    ("ts_3k", "twostage_ortho", "3k", 3000),
    ("ts_10k", "twostage_ortho", "10k", 10000),
    ("ts_25k", "twostage_ortho", "25k", 25000),
    ("ts_50k", "twostage_ortho", "50k", 50000),
    ("ts_108k", "twostage_ortho", "108k", 107941),
]

FUSION_TARGETS: list[tuple[str, list[str]]] = [
    ("plus_lgbm", ["lightgbm"]),
    ("plus_egblup", ["egblup"]),
    ("plus_lgbm_egblup", ["lightgbm", "egblup"]),
    ("plus_all_baselines", ["egblup", "lightgbm", "catboost", "mlp"]),
]

PART2_MULTISCALE: list[tuple[str, str, int, list[str]]] = [
    ("ms_1k_3k", "1k+3k", 4000, ["mm_1k", "mm_3k"]),
    ("ms_3k_10k", "3k+10k", 13000, ["mm_3k", "mm_10k"]),
    ("ms_10k_25k", "10k+25k", 35000, ["mm_10k", "mm_25k"]),
    ("ms_10k_50k", "10k+50k", 60000, ["mm_10k", "mm_50k"]),
    ("ms_25k_50k", "25k+50k", 75000, ["mm_25k", "mm_50k"]),
    ("ms_25k_108k", "25k+108k", 132941, ["mm_25k", "mm_108k"]),
    ("ms_50k_108k", "50k+108k", 157941, ["mm_50k", "mm_108k"]),
    ("ms_10k_25k_50k", "10k+25k+50k", 85000, ["mm_10k", "mm_25k", "mm_50k"]),
    ("ms_10k_25k_50k_108k", "10k+25k+50k+108k", 192941, ["mm_10k", "mm_25k", "mm_50k", "mm_108k"]),
    ("ms_retr3k_25k", "3k_retr+25k", 28000, ["retr_3k", "mm_25k"]),
    ("ms_retr3k_50k", "3k_retr+50k", 53000, ["retr_3k", "mm_50k"]),
    ("ms_retr3k_108k", "3k_retr+108k", 110941, ["retr_3k", "mm_108k"]),
]


def _load_aligned_all(results_root: Path, benchmark: str, store: G2FDataStore) -> dict:
    """Load and assert exact (Env, Hybrid) alignment across all 17 base models."""
    ref_df: pd.DataFrame | None = None
    preds: dict[str, np.ndarray] = {}
    for alias, (subdir, fname) in MODEL_SOURCES.items():
        p = results_root / subdir / benchmark / f"{fname}_oof_preds.parquet"
        if not p.exists():
            raise FileNotFoundError(f"Missing OOF parquet for {alias} on {benchmark}: {p}")
        df = pd.read_parquet(p)
        if ref_df is None:
            keep = [c for c in ["Env", "Hybrid", "Year", "Location", "cv_regime", "Yield_Mg_ha"] if c in df.columns]
            ref_df = df[keep].copy()
            ref_df["Env"] = ref_df["Env"].astype(str)
            ref_df["Hybrid"] = ref_df["Hybrid"].astype(str)
            if "cv_regime" in ref_df.columns:
                ref_df["cv_regime"] = ref_df["cv_regime"].astype(str)
        else:
            if len(df) != len(ref_df):
                raise AssertionError(f"Row count mismatch for {alias} on {benchmark}: {len(df)} != {len(ref_df)}")
            same_env = (df["Env"].astype(str).to_numpy() == ref_df["Env"].to_numpy()).all()
            same_hyb = (df["Hybrid"].astype(str).to_numpy() == ref_df["Hybrid"].to_numpy()).all()
            if not (same_env and same_hyb):
                raise AssertionError(f"(Env, Hybrid) row-order mismatch for {alias} on {benchmark}")
        preds[alias] = df["y_pred"].to_numpy(dtype=np.float64)

    assert ref_df is not None
    if benchmark == "loyo":
        fold_key = ref_df["Year"].astype(int).to_numpy()
    elif benchmark == "lolo":
        fmap = store.lolo_splits[["Env", "Hybrid", "fold_id"]].drop_duplicates(subset=["Env", "Hybrid"])
        fmap["Env"] = fmap["Env"].astype(str)
        fmap["Hybrid"] = fmap["Hybrid"].astype(str)
        merged = ref_df[["Env", "Hybrid"]].merge(fmap, on=["Env", "Hybrid"], how="left")
        if merged["fold_id"].isna().any():
            raise AssertionError("Unmatched rows when merging lolo_splits fold_id")
        fold_key = merged["fold_id"].astype(int).to_numpy()
    else:
        fold_key = np.full(len(ref_df), 2024, dtype=int)

    env_codes, _ = pd.factorize(ref_df["Env"], sort=True)
    n_envs = int(env_codes.max()) + 1
    y_true = ref_df["Yield_Mg_ha"].to_numpy(dtype=np.float64)
    env_slices = [np.flatnonzero(env_codes == e) for e in range(n_envs)]
    env_y_mean = np.array([float(y_true[idx].mean()) for idx in env_slices], dtype=np.float64)
    y_centered = y_true - env_y_mean[env_codes]

    mu_by_row: dict[str, np.ndarray] = {}
    delta_by_row: dict[str, np.ndarray] = {}
    mu_by_env: dict[str, np.ndarray] = {}
    for alias, yp in preds.items():
        m_env = np.array([float(yp[idx].mean()) for idx in env_slices], dtype=np.float64)
        mu_row = m_env[env_codes]
        mu_by_env[alias] = m_env
        mu_by_row[alias] = mu_row
        delta_by_row[alias] = yp - mu_row

    env_fold = np.array([int(fold_key[idx[0]]) for idx in env_slices], dtype=int)
    env_len = np.array([len(idx) for idx in env_slices], dtype=int)
    env_yc_list = [y_centered[idx] for idx in env_slices]
    env_yc_ss = np.array([float(np.sum((yc - yc.mean()) ** 2)) for yc in env_yc_list], dtype=np.float64)

    return {
        "df": ref_df,
        "preds": preds,
        "mu_by_row": mu_by_row,
        "delta_by_row": delta_by_row,
        "mu_by_env": mu_by_env,
        "env_y_mean": env_y_mean,
        "env_fold": env_fold,
        "env_len": env_len,
        "env_slices": env_slices,
        "env_yc_list": env_yc_list,
        "env_yc_ss": env_yc_ss,
        "fold_key": fold_key,
    }


def _run_one_combo(
    data_by_bench: dict[str, dict],
    benchmark: str,
    model_list: list[str],
    primary_alias: str | None = None,
) -> dict:
    """Evaluate both equal and nested_ortho predictions and return summaries + per_env + weights."""
    bdata = data_by_bench[benchmark]
    n_rows = len(bdata["df"])

    yp_eq = np.mean(np.column_stack([bdata["preds"][m] for m in model_list]), axis=1).astype(np.float32)
    yp_ortho = np.empty(n_rows, dtype=np.float32)
    w_env_list, w_gxe_list = [], []

    if benchmark == "prospective_2024":
        loyo_data = data_by_bench["loyo"]
        all_envs = np.ones(len(loyo_data["env_y_mean"]), dtype=bool)
        w_env, w_gxe = _fit_ortho_simplex_weights(loyo_data, model_list, all_envs)
        yp_ortho[:] = _combine_ortho(bdata, model_list, np.ones(n_rows, dtype=bool), w_env, w_gxe)
        w_env_list.append(w_env)
        w_gxe_list.append(w_gxe)
    else:
        for fk in sorted(np.unique(bdata["fold_key"]).tolist()):
            te_m = bdata["fold_key"] == fk
            cal_env_m = bdata["env_fold"] != fk
            w_env, w_gxe = _fit_ortho_simplex_weights(bdata, model_list, cal_env_m)
            yp_ortho[te_m] = _combine_ortho(bdata, model_list, te_m, w_env, w_gxe)
            w_env_list.append(w_env)
            w_gxe_list.append(w_gxe)

    mean_w_env = np.mean(np.vstack(w_env_list), axis=0)
    mean_w_gxe = np.mean(np.vstack(w_gxe_list), axis=0)

    if primary_alias and primary_alias in model_list:
        idx_p = model_list.index(primary_alias)
        tabfm_w_env = round(float(mean_w_env[idx_p]), 4)
        tabfm_w_gxe = round(float(mean_w_gxe[idx_p]), 4)
    else:
        tabfm_w_env = 1.0
        tabfm_w_gxe = 1.0

    out = {}
    for mname, yp in [("equal", yp_eq), ("nested_ortho", yp_ortho)]:
        df_ev = bdata["df"].copy()
        df_ev["y_pred"] = yp
        summ, per_env = evaluate_predictions(df_ev, min_env_n=5)
        out[mname] = {
            "summary": summ,
            "per_env": per_env,
            "tabfm_w_env": tabfm_w_env if mname == "nested_ortho" else round(1.0 / len(model_list), 4),
            "tabfm_w_gxe": tabfm_w_gxe if mname == "nested_ortho" else round(1.0 / len(model_list), 4),
            "weights_env": {m: round(float(v), 4) for m, v in zip(model_list, mean_w_env)},
            "weights_gxe": {m: round(float(v), 4) for m, v in zip(model_list, mean_w_gxe)},
        }
    return out


def _wilcoxon_pair(sa: pd.Series, sb: pd.Series, n_boot: int = 2000, seed: int = 42) -> dict:
    a_al, b_al = sa.align(sb, join="inner")
    a = a_al.to_numpy(dtype=np.float64)
    b = b_al.to_numpy(dtype=np.float64)
    diff = a - b
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        stat, pval = 0.0, 1.0
    else:
        res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
        stat, pval = float(res.statistic), float(res.pvalue)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(diff), size=(n_boot, len(diff)))
    ci_lo, ci_hi = np.percentile(diff[idx].mean(axis=1), [2.5, 97.5])
    return {
        "n_envs": int(len(diff)),
        "mean_r_a": round(float(a.mean()), 4),
        "mean_r_b": round(float(b.mean()), 4),
        "mean_delta_r": round(float(diff.mean()), 4),
        "ci95_lo": round(float(ci_lo), 4),
        "ci95_hi": round(float(ci_hi), 4),
        "win_rate_a_gt_b": round(float(np.mean(diff > 0.0)), 4),
        "wilcoxon_stat": round(stat, 2),
        "p_value": pval,
        "sig_005": bool(pval < 0.05),
        "sig_001": bool(pval < 0.01),
    }


def main() -> int:
    results_root = PROJECT_ROOT / "results"
    sweep_dir = results_root / "fusion_sweep"
    per_env_root = sweep_dir / "per_env"
    sweep_dir.mkdir(parents=True, exist_ok=True)

    store = G2FDataStore.load(PROJECT_ROOT / "data/processed", PROJECT_ROOT / "data/processed/splits")
    benchmarks = ["prospective_2024", "lolo", "loyo"]
    data_by_bench = {b: _load_aligned_all(results_root, b, store) for b in benchmarks}

    # Build combo catalog (64 total)
    combos: list[dict] = []
    for src_alias, variant, ctx_label, ctx_rows in PART1_SOURCES:
        for tgt_name, base_list in FUSION_TARGETS:
            combos.append(
                {
                    "combo_id": f"{src_alias}__{tgt_name}",
                    "part": "Part1_Context_x_Classical",
                    "tabfm_variant": variant,
                    "context_label": ctx_label,
                    "context_rows": ctx_rows,
                    "fusion_target": tgt_name,
                    "primary_alias": src_alias,
                    "models": [src_alias] + base_list,
                }
            )
    for cid, ctx_label, ctx_rows, mlist in PART2_MULTISCALE:
        combos.append(
            {
                "combo_id": cid,
                "part": "Part2_Pure_MultiScale",
                "tabfm_variant": "pure_tabfm_multiscale",
                "context_label": ctx_label,
                "context_rows": ctx_rows,
                "fusion_target": "pure_tabfm",
                "primary_alias": mlist[-1],
                "models": mlist,
            }
        )

    # Reference baseline ceiling + single models
    baseline_ref_r: dict[tuple[str, str], float] = {}
    baseline_ref_ser: dict[str, pd.Series] = {}
    mm108k_ser: dict[str, pd.Series] = {}
    for b in benchmarks:
        b_res = _run_one_combo(data_by_bench, b, ["egblup", "lightgbm", "catboost", "mlp"])
        for mname in ("equal", "nested_ortho"):
            baseline_ref_r[(b, mname)] = float(b_res[mname]["summary"]["mean_env_r"])
        pe = b_res["nested_ortho"]["per_env"].copy()
        pe["Env"] = pe["Env"].astype(str)
        baseline_ref_ser[b] = pe.set_index("Env")["pearson_r"]

        df_mm = pd.read_csv(results_root / "long_context" / b / "tabicl_multimodal_ortho_per_env_metrics.csv")
        df_mm["Env"] = df_mm["Env"].astype(str)
        mm108k_ser[b] = df_mm.set_index("Env")["pearson_r"]

    rows: list[dict] = []
    weights_out: dict[str, dict] = {}
    per_env_cache: dict[tuple[str, str], pd.Series] = {}

    for b in benchmarks:
        b_pe_dir = per_env_root / b
        b_pe_dir.mkdir(parents=True, exist_ok=True)
        for spec in combos:
            cid = spec["combo_id"]
            res = _run_one_combo(data_by_bench, b, spec["models"], primary_alias=spec["primary_alias"])
            weights_out.setdefault(cid, {})[b] = {
                "models": spec["models"],
                "w_env": res["nested_ortho"]["weights_env"],
                "w_gxe": res["nested_ortho"]["weights_gxe"],
            }
            pe_ortho = res["nested_ortho"]["per_env"]
            pe_ortho.to_csv(b_pe_dir / f"{cid}__nested_ortho_per_env_metrics.csv", index=False)
            pe_s = pe_ortho.copy()
            pe_s["Env"] = pe_s["Env"].astype(str)
            per_env_cache[(b, cid)] = pe_s.set_index("Env")["pearson_r"]

            for mname in ("equal", "nested_ortho"):
                summ = res[mname]["summary"]
                by_reg = summ.get("by_regime", {})
                r_val = float(summ["mean_env_r"])
                base_r = baseline_ref_r[(b, mname)]
                rows.append(
                    {
                        "benchmark": b,
                        "combo_id": cid,
                        "part": spec["part"],
                        "tabfm_variant": spec["tabfm_variant"],
                        "context_label": spec["context_label"],
                        "context_rows": spec["context_rows"],
                        "fusion_target": spec["fusion_target"],
                        "fusion_method": mname,
                        "n_models": len(spec["models"]),
                        "mean_env_r": round(r_val, 4),
                        "std_env_r": round(float(summ["std_env_r"]), 4),
                        "mean_env_spearman": round(float(summ["mean_env_spearman"]), 4),
                        "mean_env_rmse": round(float(summ["mean_env_rmse"]), 4),
                        "global_r": round(float(summ["global_r"]), 4),
                        "global_rmse": round(float(summ["global_rmse"]), 4),
                        "ndcg_at_10": round(float(summ["mean_ndcg_at_10"]), 4),
                        "CV0_env_r": round(float(by_reg["CV0_seenG_newE"]["mean_env_r"]), 4),
                        "CV00_env_r": round(float(by_reg["CV00_newG_newE"]["mean_env_r"]), 4),
                        "tabfm_w_env_mean": res[mname]["tabfm_w_env"],
                        "tabfm_w_gxe_mean": res[mname]["tabfm_w_gxe"],
                        "baseline_all_r": round(base_r, 4),
                        "delta_vs_all_baselines": round(r_val - base_r, 4),
                    }
                )

    df_sum = pd.DataFrame(rows)

    # Compute pct_of_108k_gain cleanly against respective 108k ceiling
    ceil_lookup: dict[tuple[str, str, str, str], float] = {}
    for _, row in df_sum.iterrows():
        if row["part"] == "Part1_Context_x_Classical" and row["context_label"] == "108k":
            ceil_lookup[(row["benchmark"], row["tabfm_variant"], row["fusion_target"], row["fusion_method"])] = float(
                row["mean_env_r"]
            )
    ms_ceil_lookup: dict[tuple[str, str], float] = {
        (row["benchmark"], row["fusion_method"]): float(row["mean_env_r"])
        for _, row in df_sum[df_sum["combo_id"] == "ms_10k_25k_50k_108k"].iterrows()
    }

    pct_gains: list[float | None] = []
    for _, row in df_sum.iterrows():
        b = row["benchmark"]
        mname = row["fusion_method"]
        base_r = float(row["baseline_all_r"])
        r_val = float(row["mean_env_r"])
        if row["part"] == "Part1_Context_x_Classical":
            var_key = "multimodal_ortho" if row["tabfm_variant"] == "retrieval_3k" else row["tabfm_variant"]
            c108 = ceil_lookup[(b, var_key, row["fusion_target"], mname)]
            denom = c108 - base_r
            pct_gains.append(round(((r_val - base_r) / denom) * 100.0, 1) if abs(denom) > 1e-6 else None)
        else:
            c108 = ms_ceil_lookup[(b, mname)]
            denom = c108 - base_r
            pct_gains.append(round(((r_val - base_r) / denom) * 100.0, 1) if abs(denom) > 1e-6 else None)
    df_sum["pct_of_108k_gain"] = pct_gains

    # Sweet-spot Wilcoxon comparisons (nested_ortho)
    stat_rows: list[dict] = []
    for b in benchmarks:
        base_ser = baseline_ref_ser[b]
        ms4_ser = per_env_cache[(b, "ms_10k_25k_50k_108k")]
        for spec in combos:
            if spec["tabfm_variant"] == "twostage_ortho":
                continue
            cid = spec["combo_id"]
            sa = per_env_cache[(b, cid)]

            w_base = _wilcoxon_pair(sa, base_ser)
            w_base.update(
                {
                    "benchmark": b,
                    "comparison_type": "vs_all_baselines",
                    "combo_id": cid,
                    "context_label": spec["context_label"],
                    "fusion_target": spec["fusion_target"],
                    "reference": "ens_all_baselines",
                }
            )
            stat_rows.append(w_base)

            if spec["part"] == "Part1_Context_x_Classical":
                ref_108 = f"mm_108k__{spec['fusion_target']}"
                if cid != ref_108:
                    w_108 = _wilcoxon_pair(sa, per_env_cache[(b, ref_108)])
                    w_108.update(
                        {
                            "benchmark": b,
                            "comparison_type": "vs_108k_fused",
                            "combo_id": cid,
                            "context_label": spec["context_label"],
                            "fusion_target": spec["fusion_target"],
                            "reference": ref_108,
                        }
                    )
                    stat_rows.append(w_108)
            else:
                w_single = _wilcoxon_pair(sa, mm108k_ser[b])
                w_single.update(
                    {
                        "benchmark": b,
                        "comparison_type": "vs_mm108k_single",
                        "combo_id": cid,
                        "context_label": spec["context_label"],
                        "fusion_target": spec["fusion_target"],
                        "reference": "mm_108k_single",
                    }
                )
                stat_rows.append(w_single)
                if cid != "ms_10k_25k_50k_108k":
                    w_ms4 = _wilcoxon_pair(sa, ms4_ser)
                    w_ms4.update(
                        {
                            "benchmark": b,
                            "comparison_type": "vs_ms_4tier",
                            "combo_id": cid,
                            "context_label": spec["context_label"],
                            "fusion_target": spec["fusion_target"],
                            "reference": "ms_10k_25k_50k_108k",
                        }
                    )
                    stat_rows.append(w_ms4)

    df_stats = pd.DataFrame(stat_rows)

    df_sum.to_csv(sweep_dir / "fusion_scaling_sweep_summary.csv", index=False)
    (sweep_dir / "fusion_scaling_sweep_summary.json").write_text(
        json.dumps(df_sum.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    (sweep_dir / "fusion_scaling_sweep_weights.json").write_text(json.dumps(weights_out, indent=2), encoding="utf-8")
    df_stats.to_csv(sweep_dir / "fusion_scaling_sweetspot_wilcoxon.csv", index=False)
    (sweep_dir / "fusion_scaling_sweetspot_wilcoxon.json").write_text(
        json.dumps(df_stats.to_dict(orient="records"), indent=2), encoding="utf-8"
    )

    print(f"Saved {len(df_sum)} sweep rows and {len(df_stats)} Wilcoxon rows.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
