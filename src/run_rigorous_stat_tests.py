"""Holm-Bonferroni + Location-clustered bootstrap statistical tests & pre-specified sweet-spot evaluation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]
BENCHMARKS = ["lolo", "loyo", "prospective_2024"]


def _holm_adjust(p_values: list[float]) -> list[float]:
    """Exact Holm-Bonferroni step-down adjusted p-values preserving original order."""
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


def _wilcoxon_two_sided(a: np.ndarray, b: np.ndarray) -> tuple[float, float]:
    diff = a - b
    nz = diff[np.abs(diff) > 1e-12]
    if len(nz) == 0:
        return 0.0, 1.0
    res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
    return float(res.statistic), float(res.pvalue)


def _location_cluster_bootstrap_ci(
    diff: np.ndarray,
    loc_codes: np.ndarray,
    n_boot: int = 5000,
    seed: int = 42,
) -> tuple[float, float]:
    """Block bootstrap over independent Location clusters (pooling Envs inside sampled Locations)."""
    n_locs = int(loc_codes.max()) + 1
    loc_slices = [np.flatnonzero(loc_codes == k) for k in range(n_locs)]
    loc_sums = np.array([float(diff[idx].sum()) for idx in loc_slices], dtype=np.float64)
    loc_counts = np.array([len(idx) for idx in loc_slices], dtype=np.float64)

    rng = np.random.default_rng(seed)
    boot_idx = rng.integers(0, n_locs, size=(n_boot, n_locs))
    tot_sum = loc_sums[boot_idx].sum(axis=1)
    tot_cnt = loc_counts[boot_idx].sum(axis=1)
    boot_means = tot_sum / np.maximum(tot_cnt, 1.0)
    return float(np.percentile(boot_means, 2.5)), float(np.percentile(boot_means, 97.5))


def _load_env_location_map(results_root: Path, benchmark: str) -> dict[str, str]:
    p = results_root / "long_context" / benchmark / "tabicl_twostage_ortho_oof_preds.parquet"
    df = pd.read_parquet(p, columns=["Env", "Location"])
    df["Env"] = df["Env"].astype(str)
    df["Location"] = df["Location"].astype(str)
    pairs = df.drop_duplicates(subset=["Env"])
    if len(pairs) != df["Env"].nunique():
        raise AssertionError(f"Non-unique Location per Env on {benchmark}")
    return dict(zip(pairs["Env"], pairs["Location"]))


def _load_all_env_series(results_root: Path, benchmark: str) -> dict[str, pd.Series]:
    """Load per-Env pearson_r Series (3-seed averaged where applicable) for every evaluated model/ensemble."""
    series_map: dict[str, pd.Series] = {}

    def _read_ser(path: Path) -> pd.Series:
        df = pd.read_csv(path)
        df["Env"] = df["Env"].astype(str)
        return df.set_index("Env")["pearson_r"].astype(np.float64)

    # 1. Classical baselines & ortho_gbdt controls
    for name in ["egblup", "lightgbm", "catboost", "mlp"]:
        series_map[name] = _read_ser(results_root / "baselines" / benchmark / f"{name}_per_env_metrics.csv")
    for name in ["ortho_lgbm", "ortho_lgbm_s1tabicl", "ortho_mm_lgbm"]:
        series_map[name] = _read_ser(results_root / "ortho_gbdt" / benchmark / f"{name}_per_env_metrics.csv")

    # 2. Seed-mean TabICLv2 models (all 6 tiers for ts & mm; Full & tiers for raw)
    tier_slugs = ["1k", "3k", "10k", "25k", "50k", "full"]
    for tslug in tier_slugs:
        p_raw = results_root / "multiseed/seed_avg" / benchmark / f"tabicl_full_raw__{tslug}_seed_mean_per_env.csv"
        if p_raw.exists():
            series_map[f"raw@{tslug}"] = _read_ser(p_raw)
        p_ts = results_root / "multiseed/seed_avg" / benchmark / f"tabicl_twostage_ortho__{tslug}_seed_mean_per_env.csv"
        p_mm = results_root / "multiseed/seed_avg" / benchmark / f"tabicl_multimodal_ortho__{tslug}_seed_mean_per_env.csv"
        if p_ts.exists():
            series_map[f"ts@{tslug}"] = _read_ser(p_ts)
        if p_mm.exists():
            series_map[f"mm@{tslug}"] = _read_ser(p_mm)

    # 3. Unified fusion grid seed-mean per-Env metrics
    pe_dir = results_root / "unified_fusion/per_env_seed_mean"
    for p in sorted(pe_dir.glob(f"{benchmark}__*.csv")):
        # filename: <benchmark>__<src>__<target>__<method>.csv
        rest = p.stem[len(benchmark) + 2 :]
        series_map[f"ens::{rest}"] = _read_ser(p)

    # 4. Matched-member M=3 multi-scale vs 3-seed per-Env metrics
    ms_dir = results_root / "unified_fusion/multiscale_per_env"
    for p in sorted(ms_dir.glob(f"{benchmark}__*.csv")):
        rest = p.stem[len(benchmark) + 2 :]
        series_map[f"ms::{rest}"] = _read_ser(p)

    return series_map


def _build_comparisons() -> list[tuple[str, str, str]]:
    """Return list of (family, model_a, model_b) matching prespecified_protocol.json."""
    comps: list[tuple[str, str, str]] = []
    tiers = ["1k", "3k", "10k", "25k", "50k"]

    # F1: Orthogonalization
    comps.extend([
        ("F1_Orthogonalization", "ts@full", "raw@full"),
        ("F1_Orthogonalization", "mm@full", "raw@full"),
        ("F1_Orthogonalization", "ortho_lgbm", "lightgbm"),
        ("F1_Orthogonalization", "ortho_lgbm_s1tabicl", "lightgbm"),
    ])

    # F2a: Raw vs Baselines
    for b in ["egblup", "lightgbm", "catboost", "mlp"]:
        comps.append(("F2a_Raw_vs_Baselines", "raw@full", b))

    # F2b: TS vs Controls
    for b in ["egblup", "lightgbm", "catboost", "mlp", "ortho_lgbm", "ortho_lgbm_s1tabicl"]:
        comps.append(("F2b_TS_vs_Controls", "ts@full", b))

    # F2c: MM vs Controls
    for b in ["egblup", "lightgbm", "catboost", "mlp", "ortho_lgbm_s1tabicl", "ortho_mm_lgbm"]:
        comps.append(("F2c_MM_vs_Controls", "mm@full", b))

    # F3a / F3b: Scaling vs Full
    for t in tiers:
        comps.append(("F3a_TS_Scaling_vs_Full", f"ts@{t}", "ts@full"))
        comps.append(("F3b_MM_Scaling_vs_Full", f"mm@{t}", "mm@full"))

    # F4: Multimodal 1D-CNN Extension
    for t in tiers + ["full"]:
        comps.append(("F4_Multimodal_CNN_Extension", f"mm@{t}", f"ts@{t}"))
    comps.append(("F4_Multimodal_CNN_Extension", "ortho_mm_lgbm", "ortho_lgbm_s1tabicl"))

    # F5a: Fusion Value-Add (both cross_fitted_ortho and equal)
    f5_sources = [
        "ts_full__plus_lgbm",
        "ts_full__plus_egblup",
        "ts_full__plus_lgbm_egblup",
        "ts_full__plus_all_4_baselines",
        "mm_full__plus_all_4_baselines",
        "ts_full__plus_ortho_lgbm_s1tabicl",
        "ts_full__plus_ortho_lgbm_egblup",
    ]
    for method in ("cross_fitted_ortho", "equal"):
        for src in f5_sources:
            comps.append(("F5a_Fusion_ValueAdd", f"ens::{src}__{method}", f"ens::none__plus_all_4_baselines__{method}"))
            comps.append(("F5a_Fusion_ValueAdd", f"ens::{src}__{method}", "ortho_lgbm_s1tabicl"))

    # F5b: Fusion Scaling vs Full (both cross_fitted_ortho and equal)
    for method in ("cross_fitted_ortho", "equal"):
        for t in tiers:
            comps.append(("F5b_Fusion_Scaling_vs_Full", f"ens::ts_{t}__plus_all_4_baselines__{method}", f"ens::ts_full__plus_all_4_baselines__{method}"))
            comps.append(("F5b_Fusion_Scaling_vs_Full", f"ens::ts_{t}__plus_lgbm_egblup__{method}", f"ens::ts_full__plus_lgbm_egblup__{method}"))

    # F6: Matched-Member M=3 Multi-Scale vs Same-Tier Multi-Seed (both cross_fitted_ortho and equal)
    for method in ("cross_fitted_ortho", "equal"):
        for var in ("ts", "mm"):
            comps.extend([
                ("F6_MultiScale_vs_MultiSeed", f"ms::{var}_ms_10k_25k_50k__{method}", f"ms::{var}_25k_3seed__{method}"),
                ("F6_MultiScale_vs_MultiSeed", f"ms::{var}_ms_25k_50k_full__{method}", f"ms::{var}_50k_3seed__{method}"),
                ("F6_MultiScale_vs_MultiSeed", f"ms::{var}_ms_25k_50k_full__{method}", f"ms::{var}_full_3seed__{method}"),
            ])

    return comps


def _evaluate_sweet_spot(
    df_tests: pd.DataFrame,
    series_by_bench: dict[str, dict[str, pd.Series]],
    protocol: dict,
) -> dict:
    """Evaluate exact pre-specified sweet-spot rule on lolo and loyo (reported alongside 2024)."""
    tiers = [("1K", "1k"), ("3K", "3k"), ("10K", "10k"), ("25K", "25k"), ("50K", "50k"), ("Full", "full")]
    tracks = [
        {
            "track": "standalone_ts",
            "keys": {lbl: f"ts@{slug}" for lbl, slug in tiers},
            "ref_key": "ts@1k",
            "stat_pairs": {lbl: (f"ts@{slug}", "ts@full", "F3a_TS_Scaling_vs_Full") for lbl, slug in tiers[:-1]},
        },
        {
            "track": "standalone_mm",
            "keys": {lbl: f"mm@{slug}" for lbl, slug in tiers},
            "ref_key": "mm@1k",
            "stat_pairs": {lbl: (f"mm@{slug}", "mm@full", "F3b_MM_Scaling_vs_Full") for lbl, slug in tiers[:-1]},
        },
        {
            "track": "fusion_ts_plus_lgbm_egblup",
            "keys": {lbl: f"ens::ts_{slug}__plus_lgbm_egblup__cross_fitted_ortho" for lbl, slug in tiers},
            "ref_key": "ens::none__plus_lgbm_egblup__cross_fitted_ortho",
            "stat_pairs": {
                lbl: (
                    f"ens::ts_{slug}__plus_lgbm_egblup__cross_fitted_ortho",
                    "ens::ts_full__plus_lgbm_egblup__cross_fitted_ortho",
                    "F5b_Fusion_Scaling_vs_Full",
                )
                for lbl, slug in tiers[:-1]
            },
        },
        {
            "track": "fusion_ts_plus_all_4_baselines",
            "keys": {lbl: f"ens::ts_{slug}__plus_all_4_baselines__cross_fitted_ortho" for lbl, slug in tiers},
            "ref_key": "ens::none__plus_all_4_baselines__cross_fitted_ortho",
            "stat_pairs": {
                lbl: (
                    f"ens::ts_{slug}__plus_all_4_baselines__cross_fitted_ortho",
                    "ens::ts_full__plus_all_4_baselines__cross_fitted_ortho",
                    "F5b_Fusion_Scaling_vs_Full",
                )
                for lbl, slug in tiers[:-1]
            },
        },
    ]

    tier_rank = {lbl: idx for idx, (lbl, _) in enumerate(tiers)}
    results: dict = {"protocol_rule": protocol["sweet_spot_rule"], "tracks": {}}

    for tr in tracks:
        tname = tr["track"]
        by_bench: dict = {}
        k_star_primary: dict[str, str] = {}

        for b in ["lolo", "loyo", "prospective_2024"]:
            smap = series_by_bench[b]
            r_ref = float(smap[tr["ref_key"]].mean())
            r_full = float(smap[tr["keys"]["Full"]].mean())
            gain_full = r_full - r_ref
            per_tier = []
            chosen_k = "Full"

            for lbl, _ in tiers:
                r_k = float(smap[tr["keys"][lbl]].mean())
                gain_k = r_k - r_ref
                frac = (gain_k / gain_full) if gain_full > 1e-12 else float("nan")
                crit1 = bool(gain_full > 0.0 and gain_k >= 0.90 * gain_full)

                if lbl == "Full":
                    p_holm = 1.0
                    ci_lo, ci_hi = 0.0, 0.0
                    crit2_holm = True
                    crit2_ci = True
                else:
                    ma, mb, fam = tr["stat_pairs"][lbl]
                    sub = df_tests[
                        (df_tests["benchmark"] == b)
                        & (df_tests["family"] == fam)
                        & (df_tests["model_a"] == ma)
                        & (df_tests["model_b"] == mb)
                    ]
                    if len(sub) != 1:
                        raise RuntimeError(f"Expected 1 stat row for {b}/{fam}/{ma}/{mb}, got {len(sub)}")
                    row = sub.iloc[0]
                    p_holm = float(row["p_holm"])
                    ci_lo = float(row["loc_ci95_lo"])
                    ci_hi = float(row["loc_ci95_hi"])
                    crit2_holm = bool(p_holm >= 0.05)
                    crit2_ci = bool(ci_lo <= 0.0 <= ci_hi)

                crit2 = bool(crit2_holm or crit2_ci)
                eligible = bool(crit1 and crit2)
                if eligible and chosen_k == "Full" and lbl != "Full":
                    chosen_k = lbl

                per_tier.append(
                    {
                        "tier": lbl,
                        "r": round(r_k, 4),
                        "r_ref": round(r_ref, 4),
                        "gain": round(gain_k, 4),
                        "gain_retention_vs_full": round(frac, 4) if np.isfinite(frac) else None,
                        "crit1_retention_ge90pct": crit1,
                        "p_holm_vs_full": p_holm,
                        "loc_ci95_vs_full": [round(ci_lo, 4), round(ci_hi, 4)],
                        "crit2_holm_ge005": crit2_holm,
                        "crit2_loc_ci_includes_0": crit2_ci,
                        "crit2_noninferior_any": crit2,
                        "eligible_sweet_spot": eligible,
                    }
                )

            by_bench[b] = {"k_star": chosen_k, "gain_full": round(gain_full, 4), "tiers": per_tier}
            if b in ("lolo", "loyo"):
                k_star_primary[b] = chosen_k

        joint_k = max(k_star_primary.values(), key=lambda x: tier_rank[x])
        results["tracks"][tname] = {
            "joint_primary_k_star": joint_k,
            "by_benchmark": by_bench,
        }
    return results


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Holm + Location-clustered bootstrap stat tests.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    results_root = args.project_root.resolve() / "results"
    stats_dir = results_root / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)
    protocol = json.loads((stats_dir / "prespecified_protocol.json").read_text(encoding="utf-8"))
    n_boot = int(protocol["statistical_inference"]["location_bootstrap_resamples"])
    boot_seed = int(protocol["statistical_inference"]["location_bootstrap_seed"])

    comparisons = _build_comparisons()
    series_by_bench: dict[str, dict[str, pd.Series]] = {}
    raw_rows: list[dict] = []

    for b in BENCHMARKS:
        smap = _load_all_env_series(results_root, b)
        series_by_bench[b] = smap
        env_to_loc = _load_env_location_map(results_root, b)
        scope = "primary" if b in protocol["primary_benchmarks"] else "descriptive_only"

        for fam, model_a, model_b in comparisons:
            if model_a not in smap or model_b not in smap:
                raise KeyError(f"Missing per-Env series on {b}: {model_a} or {model_b}")
            sa, sb = smap[model_a].align(smap[model_b], join="inner")
            if len(sa) == 0:
                raise AssertionError(f"Empty alignment on {b}: {model_a} vs {model_b}")
            a = sa.to_numpy(dtype=np.float64)
            bn = sb.to_numpy(dtype=np.float64)
            diff = a - bn

            envs = sa.index.astype(str).tolist()
            locs = [env_to_loc[e] for e in envs]
            loc_codes, uniq_locs = pd.factorize(pd.Series(locs), sort=True)
            n_locs = len(uniq_locs)

            stat_env, p_raw = _wilcoxon_two_sided(a, bn)
            ci_lo, ci_hi = _location_cluster_bootstrap_ci(diff, loc_codes, n_boot=n_boot, seed=boot_seed)

            # Location-aggregated Wilcoxon over independent spatial clusters
            df_loc = pd.DataFrame({"loc": loc_codes, "a": a, "b": bn}).groupby("loc", sort=True).mean()
            _, p_loc_raw = _wilcoxon_two_sided(df_loc["a"].to_numpy(), df_loc["b"].to_numpy())

            raw_rows.append(
                {
                    "benchmark": b,
                    "inferential_scope": scope,
                    "family": fam,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_envs": int(len(diff)),
                    "n_locations": int(n_locs),
                    "mean_r_a": round(float(a.mean()), 4),
                    "mean_r_b": round(float(bn.mean()), 4),
                    "mean_delta_r": round(float(diff.mean()), 4),
                    "median_delta_r": round(float(np.median(diff)), 4),
                    "win_rate_a_gt_b": round(float(np.mean(diff > 0.0)), 4),
                    "wilcoxon_stat_env": round(stat_env, 2),
                    "p_raw": p_raw,
                    "p_holm": np.nan,
                    "sig_holm_005": False,
                    "sig_holm_001": False,
                    "loc_ci95_lo": round(ci_lo, 4),
                    "loc_ci95_hi": round(ci_hi, 4),
                    "loc_ci_excludes_0": bool(ci_lo > 0.0 or ci_hi < 0.0),
                    "p_loc_raw": p_loc_raw,
                    "p_loc_holm": np.nan,
                    "sig_loc_holm_005": False,
                }
            )

    df_out = pd.DataFrame(raw_rows)
    # Apply Holm-Bonferroni within each (benchmark, family)
    for (b, fam), idx in df_out.groupby(["benchmark", "family"], sort=False).groups.items():
        idx_list = list(idx)
        p_adj = _holm_adjust(df_out.loc[idx_list, "p_raw"].tolist())
        p_loc_adj = _holm_adjust(df_out.loc[idx_list, "p_loc_raw"].tolist())
        df_out.loc[idx_list, "p_holm"] = p_adj
        df_out.loc[idx_list, "sig_holm_005"] = [p < 0.05 for p in p_adj]
        df_out.loc[idx_list, "sig_holm_001"] = [p < 0.01 for p in p_adj]
        df_out.loc[idx_list, "p_loc_holm"] = p_loc_adj
        df_out.loc[idx_list, "sig_loc_holm_005"] = [p < 0.05 for p in p_loc_adj]

    csv_p = stats_dir / "rigorous_stat_tests.csv"
    json_p = stats_dir / "rigorous_stat_tests.json"
    df_out.to_csv(csv_p, index=False)
    json_p.write_text(json.dumps(df_out.to_dict(orient="records"), indent=2), encoding="utf-8")

    sweet = _evaluate_sweet_spot(df_out, series_by_bench, protocol)
    sweet_p = stats_dir / "sweet_spot_evaluation.json"
    sweet_p.write_text(json.dumps(sweet, indent=2), encoding="utf-8")

    print(f"Saved {len(df_out)} rigorous hypothesis tests -> {csv_p}", flush=True)
    print(f"Saved pre-specified sweet-spot evaluation -> {sweet_p}", flush=True)
    for tname, info in sweet["tracks"].items():
        print(
            f"  [Sweet Spot] {tname}: joint={info['joint_primary_k_star']} "
            f"(lolo={info['by_benchmark']['lolo']['k_star']}, "
            f"loyo={info['by_benchmark']['loyo']['k_star']}, "
            f"2024_desc={info['by_benchmark']['prospective_2024']['k_star']})",
            flush=True,
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
