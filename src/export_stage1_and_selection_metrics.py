"""Compute Stage-1 macro-environment accuracy, breeding selection metrics (Top-10% hit rate & NDCG@10), and post-hoc equivalence checks."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, wilcoxon
from sklearn.metrics import ndcg_score, root_mean_squared_error

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ["lolo", "loyo", "prospective_2024"]
BENCH_DISPLAY = {"lolo": "LGO-5", "loyo": "LOYO", "prospective_2024": "Prospective 2024"}
SEEDS = [42, 1042, 2042]


def _holm_adjust(p_values: list[float]) -> list[float]:
    m = len(p_values)
    if m == 0:
        return []
    order = np.argsort(p_values)
    sorted_p = np.asarray([p_values[i] for i in order], dtype=np.float64)
    adj_sorted = np.empty(m, dtype=np.float64)
    running_max = 0.0
    for k, p in enumerate(sorted_p):
        val = min(1.0, (m - k) * float(p))
        running_max = max(running_max, val)
        adj_sorted[k] = running_max
    out = [0.0] * m
    for idx, val in zip(order, adj_sorted):
        out[int(idx)] = float(val)
    return out


def _wilcoxon_two_sided(a: np.ndarray, b: np.ndarray) -> float:
    diff = a - b
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 1.0
    return float(wilcoxon(a, b, alternative="two-sided", zero_method="wilcox").pvalue)


def _loc_cluster_bootstrap_ci(diff: np.ndarray, loc_codes: np.ndarray, n_boot: int = 5000, seed: int = 42) -> tuple[float, float]:
    n_locs = int(loc_codes.max()) + 1
    loc_slices = [np.flatnonzero(loc_codes == k) for k in range(n_locs)]
    loc_sums = np.array([float(diff[idx].sum()) for idx in loc_slices], dtype=np.float64)
    loc_counts = np.array([len(idx) for idx in loc_slices], dtype=np.float64)
    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_locs, size=(n_boot, n_locs))
    boot_means = loc_sums[boot_idx].sum(axis=1) / np.maximum(loc_counts[boot_idx].sum(axis=1), 1.0)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def _per_env_selection_metrics(df: pd.DataFrame, min_env_n: int = 5) -> pd.DataFrame:
    rows = []
    for env, grp in df.groupby("Env", sort=True):
        if len(grp) < min_env_n:
            continue
        yt = grp["Yield_Mg_ha"].to_numpy(dtype=np.float64)
        yp = grp["y_pred"].to_numpy(dtype=np.float64)
        n = len(yt)
        k10 = max(1, int(np.ceil(0.10 * n)))
        top_true = set(np.argsort(yt)[-k10:].tolist())
        top_pred = set(np.argsort(yp)[-k10:].tolist())
        hit10 = float(len(top_true & top_pred) / k10)
        rel = yt - float(np.min(yt)) + 1e-6
        ndcg10 = float(ndcg_score(rel.reshape(1, -1), yp.reshape(1, -1), k=min(10, n)))
        r = 0.0 if (np.std(yt) < 1e-12 or np.std(yp) < 1e-12) else float(pearsonr(yt, yp)[0])
        rows.append(
            {
                "Env": str(env),
                "Location": str(grp["Location"].iloc[0]),
                "n": int(n),
                "pearson_r": r,
                "top10_hit_rate": hit10,
                "ndcg_at_10": ndcg10,
            }
        )
    return pd.DataFrame(rows)


def compute_stage1_macro_accuracy(results_root: Path) -> pd.DataFrame:
    """Evaluate Stage-1 / implied macro-environment mean accuracy (r_macro, RMSE_macro, MAE_macro) across unique Envs."""
    sources = [
        ("egblup", "E-GBLUP (Ridge S1)", "baselines", "egblup", "y_pred"),
        ("ortho_ridge_s1", "Ortho-LGBM (Ridge S1)", "ortho_gbdt", "ortho_lgbm", "y_pred"),
        ("tabicl_s1_seed42", "TabICLv2 Stage 1 (seed 42)", "long_context", "tabicl_twostage_ortho", "mu_env_tabicl"),
        ("tabicl_s1_3seed", "TabICLv2 Stage 1 (3-seed avg)", "multiseed/seed_avg", "tabicl_twostage_ortho__full", "mu_env_tabicl"),
        ("lightgbm", "LightGBM (raw Env mean)", "baselines", "lightgbm", "y_pred"),
        ("catboost", "CatBoost (raw Env mean)", "baselines", "catboost", "y_pred"),
        ("mlp", "MLP (raw Env mean)", "baselines", "mlp", "y_pred"),
        ("tabicl_raw_full", "TabICLv2-Raw@Full (Env mean)", "multiseed/seed_avg", "tabicl_full_raw__full", "y_pred"),
    ]
    rows = []
    for b in BENCHMARKS:
        for key, label, subdir, stem, col in sources:
            p = results_root / subdir / b / f"{stem}_oof_preds.parquet"
            df = pd.read_parquet(p, columns=["Env", "Yield_Mg_ha", col])
            df["Env"] = df["Env"].astype(str)
            g = df.groupby("Env", sort=True).agg(y_env=("Yield_Mg_ha", "mean"), mu_hat=(col, "mean")).reset_index()
            ye = g["y_env"].to_numpy(dtype=np.float64)
            mh = g["mu_hat"].to_numpy(dtype=np.float64)
            r_mac = float(pearsonr(ye, mh)[0])
            rmse_mac = float(root_mean_squared_error(ye, mh))
            mae_mac = float(np.mean(np.abs(ye - mh)))
            bias_mac = float(np.mean(mh - ye))
            rows.append(
                {
                    "benchmark": b,
                    "benchmark_display": BENCH_DISPLAY[b],
                    "n_envs": int(len(g)),
                    "model_key": key,
                    "model_label": label,
                    "macro_env_r": round(r_mac, 4),
                    "macro_env_rmse": round(rmse_mac, 4),
                    "macro_env_mae": round(mae_mac, 4),
                    "macro_env_bias": round(bias_mac, 4),
                }
            )
    return pd.DataFrame(rows)


def compute_selection_metrics_and_contrasts(results_root: Path) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compute exact per-Env Top-10% hit rate & NDCG@10 for key single & fusion models plus location-clustered CIs."""
    # Single models & key ensembles (using 3-seed averaged OOF for multi-seed models & ensembles)
    model_paths = [
        ("egblup", "E-GBLUP", "baselines", "egblup_oof_preds.parquet"),
        ("lightgbm", "LightGBM", "baselines", "lightgbm_oof_preds.parquet"),
        ("catboost", "CatBoost", "baselines", "catboost_oof_preds.parquet"),
        ("mlp", "MLP", "baselines", "mlp_oof_preds.parquet"),
        ("tabicl_raw_full", "TabICLv2-Raw (Full)", "multiseed/seed_avg", "tabicl_full_raw__full_oof_preds.parquet"),
        ("ts_full_avg", "TabICLv2-TS (Full, 3-seed)", "multiseed/seed_avg", "tabicl_twostage_ortho__full_oof_preds.parquet"),
        ("mm_full_avg", "TabICLv2-MM (Full, 3-seed)", "multiseed/seed_avg", "tabicl_multimodal_ortho__full_oof_preds.parquet"),
        ("ortho_lgbm_s1t", "Ortho-LGBM (TabICL S1)", "ortho_gbdt", "ortho_lgbm_s1tabicl_oof_preds.parquet"),
        ("ortho_mm_lgbm", "Ortho-MM-LGBM (TabICL S1)", "ortho_gbdt", "ortho_mm_lgbm_oof_preds.parquet"),
        ("ens_all4_cf", "All 4 Baselines (Stack)", "unified_fusion/oof_seed_avg", "__none__plus_all_4_baselines__cross_fitted_ortho_oof.parquet"),
        ("ens_all4_eq", "All 4 Baselines (Equal)", "unified_fusion/oof_seed_avg", "__none__plus_all_4_baselines__equal_oof.parquet"),
        ("ens_ts_all4_cf", "TS@Full + All 4 (Stack)", "unified_fusion/oof_seed_avg", "__ts_full__plus_all_4_baselines__cross_fitted_ortho_oof.parquet"),
        ("ens_ts_all4_eq", "TS@Full + All 4 (Equal)", "unified_fusion/oof_seed_avg", "__ts_full__plus_all_4_baselines__equal_oof.parquet"),
        ("ens_mm_all4_cf", "MM@Full + All 4 (Stack)", "unified_fusion/oof_seed_avg", "__mm_full__plus_all_4_baselines__cross_fitted_ortho_oof.parquet"),
        ("ens_ts_lgb_egb_cf", "TS@Full + LGBM + E-GBLUP (Stack)", "unified_fusion/oof_seed_avg", "__ts_full__plus_lgbm_egblup__cross_fitted_ortho_oof.parquet"),
        ("ens_ts_olgbm_cf", "TS@Full + Ortho-LGBM (Stack)", "unified_fusion/oof_seed_avg", "__ts_full__plus_ortho_lgbm_s1tabicl__cross_fitted_ortho_oof.parquet"),
        ("ens_ts_olgbm_eq", "TS@Full + Ortho-LGBM (Equal)", "unified_fusion/oof_seed_avg", "__ts_full__plus_ortho_lgbm_s1tabicl__equal_oof.parquet"),
    ]

    # Also compute exact 3-seed mean per-Env selection metrics for TS@Full, MM@Full, and TS@Full + Ortho-LGBM + E-GBLUP directly from OOFs
    # Note: for ts_full_plus_ortho_lgbm_egblup (not in KEY_OOF_COMBOS), construct equal 3-seed avg + check existing parquets!
    summary_rows = []
    pe_cache: dict[tuple[str, str], pd.DataFrame] = {}

    for b in BENCHMARKS:
        for key, label, subdir, suffix in model_paths:
            if subdir == "unified_fusion/oof_seed_avg":
                p = results_root / subdir / f"{b}{suffix}"
            else:
                p = results_root / subdir / b / suffix
            if not p.exists():
                continue
            df = pd.read_parquet(p, columns=["Env", "Location", "Yield_Mg_ha", "y_pred"])
            pe = _per_env_selection_metrics(df, min_env_n=5)
            pe_cache[(b, key)] = pe
            summary_rows.append(
                {
                    "benchmark": b,
                    "benchmark_display": BENCH_DISPLAY[b],
                    "model_key": key,
                    "model_label": label,
                    "n_envs": int(len(pe)),
                    "mean_env_r": round(float(pe["pearson_r"].mean()), 4),
                    "top10_hit_rate": round(float(pe["top10_hit_rate"].mean()), 4),
                    "ndcg_at_10": round(float(pe["ndcg_at_10"].mean()), 4),
                }
            )

        # Also add 3-seed per-seed average (mean across seeds 42,1042,2042 of per-Env hit10 & ndcg10) for TS@Full & MM@Full
        for var_key, var_lbl, mname in [
            ("ts_full_3seed_mean", "TabICLv2-TS (Full, 3-seed mean)", "tabicl_twostage_ortho"),
            ("mm_full_3seed_mean", "TabICLv2-MM (Full, 3-seed mean)", "tabicl_multimodal_ortho"),
        ]:
            seed_pes = []
            for s in SEEDS:
                p = (results_root / "long_context" / b / f"{mname}_oof_preds.parquet") if s == 42 else (
                    results_root / "multiseed" / f"seed_{s}" / "tier_full" / b / f"{mname}_oof_preds.parquet"
                )
                df = pd.read_parquet(p, columns=["Env", "Location", "Yield_Mg_ha", "y_pred"])
                seed_pes.append(_per_env_selection_metrics(df, min_env_n=5).sort_values("Env").reset_index(drop=True))
            pe_m = seed_pes[0][["Env", "Location", "n"]].copy()
            for col in ("pearson_r", "top10_hit_rate", "ndcg_at_10"):
                pe_m[col] = np.column_stack([sp[col].to_numpy(dtype=np.float64) for sp in seed_pes]).mean(axis=1)
            pe_cache[(b, var_key)] = pe_m
            summary_rows.append(
                {
                    "benchmark": b,
                    "benchmark_display": BENCH_DISPLAY[b],
                    "model_key": var_key,
                    "model_label": var_lbl,
                    "n_envs": int(len(pe_m)),
                    "mean_env_r": round(float(pe_m["pearson_r"].mean()), 4),
                    "top10_hit_rate": round(float(pe_m["top10_hit_rate"].mean()), 4),
                    "ndcg_at_10": round(float(pe_m["ndcg_at_10"].mean()), 4),
                }
            )

        # Also construct exact equal-weight TS@Full + Ortho-LGBM + E-GBLUP & MM@Full + Ortho-LGBM + E-GBLUP
        df_olg = pd.read_parquet(results_root / "ortho_gbdt" / b / "ortho_lgbm_s1tabicl_oof_preds.parquet", columns=["Env", "Location", "Yield_Mg_ha", "y_pred"])
        df_egb = pd.read_parquet(results_root / "baselines" / b / "egblup_oof_preds.parquet", columns=["y_pred"])
        df_ts = pd.read_parquet(results_root / "multiseed/seed_avg" / b / "tabicl_twostage_ortho__full_oof_preds.parquet", columns=["y_pred"])
        df_mm = pd.read_parquet(results_root / "multiseed/seed_avg" / b / "tabicl_multimodal_ortho__full_oof_preds.parquet", columns=["y_pred"])
        for ckey, clbl, y_t in [
            ("ens_ts_olgbm_egb_eq", "TS@Full + Ortho-LGBM + E-GBLUP (Equal)", df_ts["y_pred"].to_numpy()),
            ("ens_mm_olgbm_egb_eq", "MM@Full + Ortho-LGBM + E-GBLUP (Equal)", df_mm["y_pred"].to_numpy()),
        ]:
            df_c = df_olg[["Env", "Location", "Yield_Mg_ha"]].copy()
            df_c["y_pred"] = (y_t + df_olg["y_pred"].to_numpy() + df_egb["y_pred"].to_numpy()) / 3.0
            pe_c = _per_env_selection_metrics(df_c, min_env_n=5)
            pe_cache[(b, ckey)] = pe_c
            summary_rows.append(
                {
                    "benchmark": b,
                    "benchmark_display": BENCH_DISPLAY[b],
                    "model_key": ckey,
                    "model_label": clbl,
                    "n_envs": int(len(pe_c)),
                    "mean_env_r": round(float(pe_c["pearson_r"].mean()), 4),
                    "top10_hit_rate": round(float(pe_c["top10_hit_rate"].mean()), 4),
                    "ndcg_at_10": round(float(pe_c["ndcg_at_10"].mean()), 4),
                }
            )

    contrasts = [
        ("ts_full_3seed_mean", "tabicl_raw_full", "TS@Full vs Raw@Full"),
        ("ortho_lgbm_s1t", "lightgbm", "Ortho-LGBM vs LightGBM"),
        ("ts_full_3seed_mean", "ortho_lgbm_s1t", "TS@Full vs Ortho-LGBM (S1-T)"),
        ("ens_ts_all4_cf", "ens_all4_cf", "TS@Full+All4 vs All4 Baselines (Stack)"),
        ("ens_ts_olgbm_cf", "ortho_lgbm_s1t", "TS@Full+Ortho-LGBM vs Ortho-LGBM (Stack)"),
        ("ens_ts_olgbm_eq", "ortho_lgbm_s1t", "TS@Full+Ortho-LGBM vs Ortho-LGBM (Equal)"),
    ]

    contrast_rows = []
    for b in BENCHMARKS:
        for metric in ("top10_hit_rate", "ndcg_at_10"):
            p_loc_list = []
            tmp_rows = []
            for ma, mb, lbl in contrasts:
                if (b, ma) not in pe_cache or (b, mb) not in pe_cache:
                    continue
                pa = pe_cache[(b, ma)].set_index("Env")
                pb = pe_cache[(b, mb)].set_index("Env")
                common = pa.index.intersection(pb.index)
                a = pa.loc[common, metric].to_numpy(dtype=np.float64)
                bn = pb.loc[common, metric].to_numpy(dtype=np.float64)
                diff = a - bn
                loc_codes, uniq_locs = pd.factorize(pa.loc[common, "Location"], sort=True)
                ci_lo, ci_hi = _loc_cluster_bootstrap_ci(diff, loc_codes, n_boot=5000, seed=42)
                df_loc = pd.DataFrame({"loc": loc_codes, "a": a, "b": bn}).groupby("loc", sort=True).mean()
                p_loc = _wilcoxon_two_sided(df_loc["a"].to_numpy(), df_loc["b"].to_numpy())
                p_loc_list.append(p_loc)
                tmp_rows.append(
                    {
                        "benchmark": b,
                        "benchmark_display": BENCH_DISPLAY[b],
                        "metric": metric,
                        "contrast": lbl,
                        "n_envs": int(len(common)),
                        "n_locations": int(len(uniq_locs)),
                        "mean_a": round(float(a.mean()), 4),
                        "mean_b": round(float(bn.mean()), 4),
                        "delta": round(float(diff.mean()), 4),
                        "loc_ci95_lo": round(ci_lo, 4),
                        "loc_ci95_hi": round(ci_hi, 4),
                        "p_loc_raw": p_loc,
                    }
                )
            p_adj = _holm_adjust(p_loc_list)
            for row, padj in zip(tmp_rows, p_adj):
                row["p_loc_holm"] = padj
                row["sig_loc_holm_005"] = bool(padj < 0.05)
                contrast_rows.append(row)

    return pd.DataFrame(summary_rows), pd.DataFrame(contrast_rows)


def compute_posthoc_equivalence_sensitivity(results_root: Path, margin: float = -0.01) -> dict:
    """Post-hoc equivalence sensitivity check: smallest K whose Location-clustered 95% CI lower bound > -0.01."""
    sw = json.loads((results_root / "stats/sweet_spot_evaluation.json").read_text(encoding="utf-8"))
    out = {
        "analysis_type": "post_hoc_equivalence_sensitivity",
        "equivalence_margin_delta_r": margin,
        "criterion": "Location-clustered 95% bootstrap CI lower bound of Delta r(K - Full) > -0.01",
        "tracks": {},
    }
    tier_rank = {"1K": 0, "3K": 1, "10K": 2, "25K": 3, "50K": 4, "Full": 5}
    for tname, tinfo in sw["tracks"].items():
        b_res = {}
        prim_ks = []
        for b in ("lolo", "loyo", "prospective_2024"):
            tiers_out = []
            chosen = "Full"
            for tr in tinfo["by_benchmark"][b]["tiers"]:
                ci_lo, ci_hi = tr["loc_ci95_vs_full"]
                equiv_ok = bool(ci_lo > margin)
                if equiv_ok and chosen == "Full" and tr["tier"] != "Full":
                    chosen = tr["tier"]
                tiers_out.append(
                    {
                        "tier": tr["tier"],
                        "r": tr["r"],
                        "loc_ci95_vs_full": [ci_lo, ci_hi],
                        "passes_posthoc_equiv_margin_gt_neg001": equiv_ok,
                    }
                )
            b_res[BENCH_DISPLAY[b]] = {"k_equiv": chosen, "tiers": tiers_out}
            if b in ("lolo", "loyo"):
                prim_ks.append(chosen)
        out["tracks"][tname] = {
            "joint_primary_k_equiv": max(prim_ks, key=lambda x: tier_rank[x]),
            "by_benchmark": b_res,
        }
    return out


def main() -> int:
    parser = argparse.ArgumentParser(description="Export Stage-1 macro accuracy, selection metrics, and post-hoc equivalence.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()
    results_root = args.project_root.resolve() / "results"
    stats_dir = results_root / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    df_s1 = compute_stage1_macro_accuracy(results_root)
    df_s1.to_csv(stats_dir / "stage1_macro_env_accuracy.csv", index=False)
    print("=== STAGE-1 MACRO-ENVIRONMENT ACCURACY ===")
    print(df_s1.to_string(index=False))

    df_sel, df_con = compute_selection_metrics_and_contrasts(results_root)
    df_sel.to_csv(stats_dir / "selection_metrics_summary.csv", index=False)
    df_con.to_csv(stats_dir / "selection_metrics_contrasts.csv", index=False)
    print("\n=== BREEDING SELECTION METRICS (TOP-10% HIT RATE & NDCG@10) ===")
    print(df_sel[df_sel["benchmark"].isin(["lolo", "loyo"])].to_string(index=False))
    print("\n=== SELECTION METRICS LOCATION-CLUSTERED CONTRASTS (LGO-5 & LOYO) ===")
    print(df_con[df_con["benchmark"].isin(["lolo", "loyo"])].to_string(index=False))

    eq = compute_posthoc_equivalence_sensitivity(results_root, margin=-0.01)
    (stats_dir / "posthoc_equivalence_sensitivity.json").write_text(json.dumps(eq, indent=2), encoding="utf-8")
    print("\n=== POST-HOC EQUIVALENCE SENSITIVITY (CI_lo > -0.01) ===")
    for tname, info in eq["tracks"].items():
        print(
            f"  {tname}: joint={info['joint_primary_k_equiv']} "
            f"(LGO-5={info['by_benchmark']['LGO-5']['k_equiv']}, "
            f"LOYO={info['by_benchmark']['LOYO']['k_equiv']}, "
            f"2024={info['by_benchmark']['Prospective 2024']['k_equiv']})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
