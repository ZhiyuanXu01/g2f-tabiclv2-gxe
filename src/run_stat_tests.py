"""Paired Wilcoxon signed-rank statistical tests across per-environment Pearson r."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

PROJECT_ROOT = Path(__file__).resolve().parents[1]

MODEL_ENV_PATHS: dict[str, tuple[str, str]] = {
    # Baselines
    "egblup": ("baselines", "egblup"),
    "lightgbm": ("baselines", "lightgbm"),
    "catboost": ("baselines", "catboost"),
    "mlp": ("baselines", "mlp"),
    # 3K Retrieval TabFM
    "ortho_neural_tabicl": ("tabfm", "ortho_neural_tabicl"),
    "gxe_tabfm_hybrid": ("tabfm", "gxe_tabfm_hybrid"),
    # Long-Context TabICLv2 across all 6 tiers
    "tabicl_raw_1k": ("long_context_1k", "tabicl_full_raw"),
    "tabicl_twostage_1k": ("long_context_1k", "tabicl_twostage_ortho"),
    "tabicl_multimodal_1k": ("long_context_1k", "tabicl_multimodal_ortho"),
    "tabicl_raw_3k": ("long_context_3k", "tabicl_full_raw"),
    "tabicl_twostage_3k": ("long_context_3k", "tabicl_twostage_ortho"),
    "tabicl_multimodal_3k": ("long_context_3k", "tabicl_multimodal_ortho"),
    "tabicl_raw_10k": ("long_context_10k", "tabicl_full_raw"),
    "tabicl_twostage_10k": ("long_context_10k", "tabicl_twostage_ortho"),
    "tabicl_multimodal_10k": ("long_context_10k", "tabicl_multimodal_ortho"),
    "tabicl_raw_25k": ("long_context_25k", "tabicl_full_raw"),
    "tabicl_twostage_25k": ("long_context_25k", "tabicl_twostage_ortho"),
    "tabicl_multimodal_25k": ("long_context_25k", "tabicl_multimodal_ortho"),
    "tabicl_raw_50k": ("long_context_50k", "tabicl_full_raw"),
    "tabicl_twostage_50k": ("long_context_50k", "tabicl_twostage_ortho"),
    "tabicl_multimodal_50k": ("long_context_50k", "tabicl_multimodal_ortho"),
    "tabicl_raw_108k": ("long_context", "tabicl_full_raw"),
    "tabicl_twostage_108k": ("long_context", "tabicl_twostage_ortho"),
    "tabicl_multimodal_108k": ("long_context", "tabicl_multimodal_ortho"),
    # Key Fusion Models (nested_ortho)
    "ens_all_baselines": ("fusion", "ens_all_baselines__nested_ortho"),
    "ens_egblup_lgbm_catboost": ("fusion", "ens_egblup_lgbm_catboost__nested_ortho"),
    "ens_tabfm_multiscale_mm": ("fusion", "ens_tabfm_multiscale_mm__nested_ortho"),
    "ens_tabfm108k_lgbm": ("fusion", "ens_tabfm108k_lgbm__nested_ortho"),
    "ens_tabfm108k_egblup": ("fusion", "ens_tabfm108k_egblup__nested_ortho"),
    "ens_tabfm108k_lgbm_egblup": ("fusion", "ens_tabfm108k_lgbm_egblup__nested_ortho"),
    "ens_tabfm108k_all_baselines": ("fusion", "ens_tabfm108k_all_baselines__nested_ortho"),
    "ens_grand_all_families": ("fusion", "ens_grand_all_families__nested_ortho"),
}

COMPARISONS: list[tuple[str, str, str]] = [
    # 1. Orthogonalization vs Raw
    ("1_Orthogonalization", "tabicl_twostage_108k", "tabicl_raw_108k"),
    ("1_Orthogonalization", "tabicl_multimodal_108k", "tabicl_raw_108k"),
    # 2. Multimodal 1D-CNN vs Tabular Two-Stage across tiers
    ("2_Multimodal_CNN", "tabicl_multimodal_10k", "tabicl_twostage_10k"),
    ("2_Multimodal_CNN", "tabicl_multimodal_25k", "tabicl_twostage_25k"),
    ("2_Multimodal_CNN", "tabicl_multimodal_50k", "tabicl_twostage_50k"),
    ("2_Multimodal_CNN", "tabicl_multimodal_108k", "tabicl_twostage_108k"),
    # 3. Context Scaling (1K..108K and vs 3K retrieval)
    ("3_Context_Scaling", "tabicl_multimodal_108k", "tabicl_multimodal_1k"),
    ("3_Context_Scaling", "tabicl_multimodal_108k", "tabicl_multimodal_3k"),
    ("3_Context_Scaling", "tabicl_multimodal_108k", "tabicl_multimodal_10k"),
    ("3_Context_Scaling", "tabicl_multimodal_108k", "tabicl_multimodal_25k"),
    ("3_Context_Scaling", "tabicl_multimodal_108k", "tabicl_multimodal_50k"),
    ("3_Context_Scaling", "tabicl_multimodal_108k", "ortho_neural_tabicl"),
    ("3_Context_Scaling", "tabicl_twostage_108k", "tabicl_twostage_1k"),
    ("3_Context_Scaling", "tabicl_twostage_108k", "tabicl_twostage_3k"),
    ("3_Context_Scaling", "tabicl_twostage_108k", "tabicl_twostage_10k"),
    # 4. Pure Long-Context TabFM vs Classical Baselines & 3K Hybrid
    ("4_vs_Baselines", "tabicl_multimodal_108k", "egblup"),
    ("4_vs_Baselines", "tabicl_multimodal_108k", "lightgbm"),
    ("4_vs_Baselines", "tabicl_multimodal_108k", "catboost"),
    ("4_vs_Baselines", "tabicl_multimodal_108k", "mlp"),
    ("4_vs_Baselines", "tabicl_multimodal_108k", "gxe_tabfm_hybrid"),
    ("4_vs_Baselines", "tabicl_twostage_108k", "egblup"),
    ("4_vs_Baselines", "tabicl_twostage_108k", "lightgbm"),
    # 5. Multi-Model Fusion Value-Add
    ("5_Fusion_ValueAdd", "ens_tabfm108k_lgbm_egblup", "ens_all_baselines"),
    ("5_Fusion_ValueAdd", "ens_tabfm108k_lgbm_egblup", "egblup"),
    ("5_Fusion_ValueAdd", "ens_tabfm108k_lgbm_egblup", "lightgbm"),
    ("5_Fusion_ValueAdd", "ens_tabfm108k_lgbm_egblup", "tabicl_multimodal_108k"),
    ("5_Fusion_ValueAdd", "ens_tabfm108k_all_baselines", "ens_all_baselines"),
    ("5_Fusion_ValueAdd", "ens_grand_all_families", "ens_all_baselines"),
    ("5_Fusion_ValueAdd", "ens_grand_all_families", "ens_egblup_lgbm_catboost"),
    ("5_Fusion_ValueAdd", "ens_grand_all_families", "tabicl_multimodal_108k"),
    ("5_Fusion_ValueAdd", "ens_tabfm_multiscale_mm", "tabicl_multimodal_108k"),
    ("5_Fusion_ValueAdd", "ens_tabfm_multiscale_mm", "tabicl_multimodal_50k"),
]


def _load_env_r(results_root: Path, benchmark: str, model_key: str) -> pd.Series:
    subdir, fname = MODEL_ENV_PATHS[model_key]
    p = results_root / subdir / benchmark / f"{fname}_per_env_metrics.csv"
    df = pd.read_csv(p)
    df["Env"] = df["Env"].astype(str)
    return df.set_index("Env")["pearson_r"]


def _bootstrap_ci(diff: np.ndarray, n_boot: int = 2000, seed: int = 42) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    n = len(diff)
    idx = rng.integers(0, n, size=(n_boot, n))
    means = diff[idx].mean(axis=1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


def main() -> int:
    results_root = PROJECT_ROOT / "results"
    stats_dir = results_root / "stats"
    stats_dir.mkdir(parents=True, exist_ok=True)

    rows: list[dict] = []
    for benchmark in ["prospective_2024", "lolo", "loyo"]:
        cache: dict[str, pd.Series] = {}
        for mkey in MODEL_ENV_PATHS:
            subdir, fname = MODEL_ENV_PATHS[mkey]
            p = results_root / subdir / benchmark / f"{fname}_per_env_metrics.csv"
            if p.exists():
                cache[mkey] = _load_env_r(results_root, benchmark, mkey)

        for family, model_a, model_b in COMPARISONS:
            if model_a not in cache or model_b not in cache:
                continue
            sa, sb = cache[model_a].align(cache[model_b], join="inner")
            a = sa.to_numpy(dtype=np.float64)
            b = sb.to_numpy(dtype=np.float64)
            diff = a - b
            nonzero = diff[np.abs(diff) > 1e-12]
            if len(nonzero) == 0:
                pval = 1.0
                stat = 0.0
            else:
                res = wilcoxon(a, b, alternative="two-sided", zero_method="wilcox")
                stat = float(res.statistic)
                pval = float(res.pvalue)
            ci_lo, ci_hi = _bootstrap_ci(diff, n_boot=2000, seed=42)
            rows.append(
                {
                    "benchmark": benchmark,
                    "family": family,
                    "model_a": model_a,
                    "model_b": model_b,
                    "n_envs": int(len(diff)),
                    "mean_r_a": round(float(a.mean()), 4),
                    "mean_r_b": round(float(b.mean()), 4),
                    "mean_delta_r": round(float(diff.mean()), 4),
                    "median_delta_r": round(float(np.median(diff)), 4),
                    "ci95_lo": round(ci_lo, 4),
                    "ci95_hi": round(ci_hi, 4),
                    "win_rate_a_gt_b": round(float(np.mean(diff > 0.0)), 4),
                    "wilcoxon_stat": round(stat, 2),
                    "p_value": pval,
                    "sig_005": bool(pval < 0.05),
                    "sig_001": bool(pval < 0.01),
                }
            )

    df_out = pd.DataFrame(rows)
    df_out.to_csv(stats_dir / "wilcoxon_pairwise_tests.csv", index=False)
    (stats_dir / "wilcoxon_pairwise_tests.json").write_text(
        json.dumps(df_out.to_dict(orient="records"), indent=2), encoding="utf-8"
    )
    print(f"Saved {len(df_out)} Wilcoxon pairwise comparisons.", flush=True)
    print(df_out[df_out["family"].isin(["1_Orthogonalization", "4_vs_Baselines", "5_Fusion_ValueAdd"])].to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
