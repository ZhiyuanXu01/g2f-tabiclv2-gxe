"""Aggregate 3-seed (42, 1042, 2042) Long-Context TabICLv2 scaling results and seed-averaged OOF predictions."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.metrics import evaluate_predictions

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 1042, 2042]
BENCHMARKS = ["prospective_2024", "lolo", "loyo"]
TIERS = [
    ("1K", "1k", "long_context_1k"),
    ("3K", "3k", "long_context_3k"),
    ("10K", "10k", "long_context_10k"),
    ("25K", "25k", "long_context_25k"),
    ("50K", "50k", "long_context_50k"),
    ("Full", "full", "long_context"),
]
MODELS = ["tabicl_full_raw", "tabicl_twostage_ortho", "tabicl_multimodal_ortho"]
EXPECTED_ROWS = {"prospective_2024": 9486, "lolo": 107941, "loyo": 107941}


def resolve_seed_dir(results_root: Path, seed: int, tier_slug: str, seed42_dir: str) -> Path:
    if int(seed) == 42:
        return results_root / seed42_dir
    return results_root / "multiseed" / f"seed_{seed}" / f"tier_{tier_slug}"


def _verify_and_load_run(base_dir: Path, benchmark: str, model: str) -> tuple[pd.DataFrame, dict, pd.DataFrame] | None:
    pq = base_dir / benchmark / f"{model}_oof_preds.parquet"
    sj = base_dir / benchmark / f"{model}_summary.json"
    pe_p = base_dir / benchmark / f"{model}_per_env_metrics.csv"
    if not (pq.exists() and sj.exists() and pe_p.exists()):
        return None
    info = json.loads(sj.read_text(encoding="utf-8"))
    folds = info.get("fold_details", [])
    if not folds or any(str(fd.get("device", "")) != "cuda" for fd in folds):
        raise RuntimeError(f"Non-CUDA or missing fold details in {sj}")
    df_oof = pd.read_parquet(pq)
    exp_n = EXPECTED_ROWS[benchmark]
    if len(df_oof) != exp_n:
        raise AssertionError(f"Row count mismatch in {pq}: {len(df_oof)} != {exp_n}")
    if not np.isfinite(df_oof["y_pred"].to_numpy(dtype=np.float64)).all():
        raise AssertionError(f"Non-finite y_pred in {pq}")
    df_pe = pd.read_csv(pe_p)
    df_pe["Env"] = df_pe["Env"].astype(str)
    return df_oof, info, df_pe


def main() -> int:
    parser = argparse.ArgumentParser(description="Aggregate 3-seed TabICLv2 scaling runs.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    results_root = args.project_root.resolve() / "results"
    out_root = results_root / "multiseed"
    seed_avg_dir = out_root / "seed_avg"
    seed_avg_dir.mkdir(parents=True, exist_ok=True)

    per_seed_rows: list[dict] = []
    agg_rows: list[dict] = []

    for benchmark in BENCHMARKS:
        b_avg_dir = seed_avg_dir / benchmark
        b_avg_dir.mkdir(parents=True, exist_ok=True)
        for model in MODELS:
            for ctx_label, tier_slug, seed42_dir in TIERS:
                seed_oofs: list[pd.DataFrame] = []
                seed_pes: list[pd.DataFrame] = []
                seed_records: list[dict] = []
                seeds_found: list[int] = []

                for seed in SEEDS:
                    sdir = resolve_seed_dir(results_root, seed, tier_slug, seed42_dir)
                    loaded = _verify_and_load_run(sdir, benchmark, model)
                    if loaded is None:
                        continue
                    df_oof, info, df_pe = loaded
                    seeds_found.append(seed)
                    seed_oofs.append(df_oof)
                    seed_pes.append(df_pe)

                    by_reg = info.get("by_regime", {})
                    cv0_r = by_reg.get("CV0_seenG_newE", {}).get("mean_env_r", np.nan)
                    cv00_r = by_reg.get("CV00_newG_newE", {}).get("mean_env_r", np.nan)
                    ctx_vals = [int(fd["context_rows"]) for fd in info.get("fold_details", [])]
                    rec = {
                        "seed": seed,
                        "sampling_mode": "stratified" if seed == 42 else "nested_stratified",
                        "benchmark": benchmark,
                        "context_label": ctx_label,
                        "tier_slug": tier_slug,
                        "model": model,
                        "context_rows_mean": round(float(np.mean(ctx_vals)), 1),
                        "mean_env_r": round(float(info["mean_env_r"]), 4),
                        "std_env_r": round(float(info["std_env_r"]), 4),
                        "mean_env_spearman": round(float(info["mean_env_spearman"]), 4),
                        "mean_env_rmse": round(float(info["mean_env_rmse"]), 4),
                        "global_r": round(float(info["global_r"]), 4),
                        "global_rmse": round(float(info["global_rmse"]), 4),
                        "ndcg_at_10": round(float(info["mean_ndcg_at_10"]), 4),
                        "top10_hit_rate": round(float(info["mean_top10_hit_rate"]), 4),
                        "CV0_env_r": round(float(cv0_r), 4) if np.isfinite(cv0_r) else np.nan,
                        "CV00_env_r": round(float(cv00_r), 4) if np.isfinite(cv00_r) else np.nan,
                        "fit_time_sec": round(float(info.get("fit_time_sec", np.nan)), 2),
                    }
                    per_seed_rows.append(rec)
                    seed_records.append(rec)

                # Enforce completeness for all required 3-seed cells
                is_req_3seed = model in ("tabicl_twostage_ortho", "tabicl_multimodal_ortho") or (
                    benchmark == "prospective_2024" and model == "tabicl_full_raw"
                )
                if is_req_3seed and len(seeds_found) != 3:
                    raise RuntimeError(
                        f"Missing seeds for required 3-seed cell {benchmark}/{model}/{ctx_label}: found {seeds_found}"
                    )
                if not seeds_found:
                    continue

                # Assert identical row alignment across seeds, then average OOF predictions + quantiles
                ref_oof = seed_oofs[0].copy()
                ref_env = ref_oof["Env"].astype(str).to_numpy()
                ref_hyb = ref_oof["Hybrid"].astype(str).to_numpy()
                for k_idx in range(1, len(seed_oofs)):
                    if not (
                        (seed_oofs[k_idx]["Env"].astype(str).to_numpy() == ref_env).all()
                        and (seed_oofs[k_idx]["Hybrid"].astype(str).to_numpy() == ref_hyb).all()
                    ):
                        raise AssertionError(
                            f"Seed OOF row alignment mismatch for {benchmark}/{model}/{ctx_label}"
                        )

                avg_oof = ref_oof.copy()
                avg_cols = ["y_pred", "y_var", "mu_env_tabicl", "var_env_tabicl", "delta_tabicl", "var_gxe_tabicl"]
                avg_cols += [c for c in ref_oof.columns if c.startswith("q_")]
                for col in avg_cols:
                    if col in ref_oof.columns:
                        mat = np.column_stack([df[col].to_numpy(dtype=np.float64) for df in seed_oofs])
                        avg_oof[col] = mat.mean(axis=1).astype(np.float32)

                avg_oof_p = b_avg_dir / f"{model}__{tier_slug}_oof_preds.parquet"
                avg_oof.to_parquet(avg_oof_p, index=False)
                ens_sum, ens_pe = evaluate_predictions(avg_oof, min_env_n=5)
                ens_pe.to_csv(b_avg_dir / f"{model}__{tier_slug}_pred_avg_per_env.csv", index=False)

                # Seed-mean per-Env metrics (for exact hypothesis tests paired on Env across seeds)
                pe_ref = seed_pes[0].sort_values("Env").reset_index(drop=True)
                for k_idx in range(1, len(seed_pes)):
                    pe_k = seed_pes[k_idx].sort_values("Env").reset_index(drop=True)
                    if not (pe_k["Env"].to_numpy() == pe_ref["Env"].to_numpy()).all():
                        raise AssertionError(f"Per-env Env mismatch for {benchmark}/{model}/{ctx_label}")
                r_mat = np.column_stack(
                    [pe.sort_values("Env")["pearson_r"].to_numpy(dtype=np.float64) for pe in seed_pes]
                )
                sp_mat = np.column_stack(
                    [pe.sort_values("Env")["spearman_r"].to_numpy(dtype=np.float64) for pe in seed_pes]
                )
                rmse_mat = np.column_stack(
                    [pe.sort_values("Env")["rmse"].to_numpy(dtype=np.float64) for pe in seed_pes]
                )
                seed_mean_pe = pe_ref[["Env", "Location", "Year", "cv_regime", "n"]].copy() if all(
                    c in pe_ref.columns for c in ("Location", "Year", "cv_regime", "n")
                ) else pe_ref[["Env", "n"]].copy()
                seed_mean_pe["pearson_r"] = r_mat.mean(axis=1)
                seed_mean_pe["pearson_r_sd"] = r_mat.std(axis=1, ddof=1) if len(seed_pes) > 1 else 0.0
                seed_mean_pe["spearman_r"] = sp_mat.mean(axis=1)
                seed_mean_pe["rmse"] = rmse_mat.mean(axis=1)
                seed_mean_pe.to_csv(b_avg_dir / f"{model}__{tier_slug}_seed_mean_per_env.csv", index=False)

                # Compute cross-seed summary statistics
                df_sr = pd.DataFrame(seed_records)
                nested_sr = df_sr[df_sr["seed"].isin([1042, 2042])]
                ens_reg = ens_sum.get("by_regime", {})

                def _ms(series: pd.Series) -> tuple[float, float]:
                    vals = pd.to_numeric(series, errors="coerce").dropna().to_numpy(dtype=np.float64)
                    if len(vals) == 0:
                        return float("nan"), float("nan")
                    return round(float(vals.mean()), 4), round(float(vals.std(ddof=1)) if len(vals) > 1 else 0.0, 4)

                r_m, r_sd = _ms(df_sr["mean_env_r"])
                sp_m, sp_sd = _ms(df_sr["mean_env_spearman"])
                ermse_m, ermse_sd = _ms(df_sr["mean_env_rmse"])
                gr_m, gr_sd = _ms(df_sr["global_r"])
                grmse_m, grmse_sd = _ms(df_sr["global_rmse"])
                nd_m, nd_sd = _ms(df_sr["ndcg_at_10"])
                cv0_m, cv0_sd = _ms(df_sr["CV0_env_r"])
                cv00_m, cv00_sd = _ms(df_sr["CV00_env_r"])
                nest_m, nest_sd = _ms(nested_sr["mean_env_r"])

                agg_rows.append(
                    {
                        "benchmark": benchmark,
                        "model": model,
                        "context_label": ctx_label,
                        "tier_slug": tier_slug,
                        "n_seeds": int(len(seeds_found)),
                        "seeds": ",".join(str(s) for s in seeds_found),
                        "context_rows_mean": round(float(df_sr["context_rows_mean"].mean()), 1),
                        "mean_env_r_mean": r_m,
                        "mean_env_r_sd": r_sd,
                        "nested_only_env_r_mean": nest_m,
                        "nested_only_env_r_sd": nest_sd,
                        "pred_avg_mean_env_r": round(float(ens_sum["mean_env_r"]), 4),
                        "mean_env_spearman_mean": sp_m,
                        "mean_env_spearman_sd": sp_sd,
                        "mean_env_rmse_mean": ermse_m,
                        "mean_env_rmse_sd": ermse_sd,
                        "pred_avg_mean_env_rmse": round(float(ens_sum["mean_env_rmse"]), 4),
                        "global_r_mean": gr_m,
                        "global_r_sd": gr_sd,
                        "global_rmse_mean": grmse_m,
                        "global_rmse_sd": grmse_sd,
                        "ndcg_at_10_mean": nd_m,
                        "ndcg_at_10_sd": nd_sd,
                        "CV0_env_r_mean": cv0_m,
                        "CV0_env_r_sd": cv0_sd,
                        "CV00_env_r_mean": cv00_m,
                        "CV00_env_r_sd": cv00_sd,
                        "pred_avg_CV0_env_r": round(float(ens_reg["CV0_seenG_newE"]["mean_env_r"]), 4),
                        "pred_avg_CV00_env_r": round(float(ens_reg["CV00_newG_newE"]["mean_env_r"]), 4),
                    }
                )

    df_ps = pd.DataFrame(per_seed_rows)
    df_agg = pd.DataFrame(agg_rows)
    ps_csv = out_root / "multiseed_per_seed_summary.csv"
    agg_csv = out_root / "multiseed_scaling_summary.csv"
    agg_json = out_root / "multiseed_scaling_summary.json"
    df_ps.to_csv(ps_csv, index=False)
    df_agg.to_csv(agg_csv, index=False)
    agg_json.write_text(json.dumps(agg_rows, indent=2), encoding="utf-8")

    print(f"Saved {len(df_ps)} per-seed rows -> {ps_csv}", flush=True)
    print(f"Saved {len(df_agg)} aggregated cells -> {agg_csv}", flush=True)
    print(
        df_agg[df_agg["n_seeds"] == 3][
            ["benchmark", "model", "context_label", "mean_env_r_mean", "mean_env_r_sd", "pred_avg_mean_env_r", "mean_env_rmse_mean"]
        ].to_string(index=False),
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
