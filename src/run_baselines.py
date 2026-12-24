"""Unified baseline benchmark runner for prospective_2024, LOYO, and LOLO."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from src.features import FoldFeatureBuilder, G2FDataStore, make_inner_val_mask
from src.metrics import evaluate_predictions
from src.models import CatBoostModel, EGBLUPModel, LightGBMModel, MLPBaselineModel


def build_model(model_name: str, cfg: dict, device_mode: str = "auto"):
    seed = int(cfg["seed"])
    if model_name == "egblup":
        return EGBLUPModel(
            alpha_e_grid=cfg["egblup"]["alpha_e_grid"],
            alpha_g_grid=cfg["egblup"]["alpha_g_grid"],
            alpha_ge_grid=cfg["egblup"]["alpha_ge_grid"],
        )
    if model_name == "lightgbm":
        return LightGBMModel(params=cfg["lightgbm"], seed=seed)
    if model_name == "catboost":
        return CatBoostModel(params=cfg["catboost"], seed=seed)
    if model_name == "mlp":
        return MLPBaselineModel(params=cfg["mlp"], seed=seed, device_mode=device_mode)
    raise ValueError(f"Unknown model: {model_name}")


def get_folds(benchmark: str, store: G2FDataStore) -> list[tuple[str, pd.DataFrame, pd.DataFrame]]:
    if benchmark == "prospective_2024":
        return [("2024", store.pheno_train.copy(), store.prosp_2024_tags.copy())]
    if benchmark == "loyo":
        loyo = store.loyo_splits
        folds = []
        for yr in sorted(loyo["fold_year"].unique().tolist()):
            te_mask = loyo["fold_year"] == yr
            folds.append((f"year_{yr}", loyo.loc[~te_mask].copy(), loyo.loc[te_mask].copy()))
        return folds
    if benchmark == "lolo":
        lolo = store.lolo_splits
        folds = []
        for fid in sorted(lolo["fold_id"].unique().tolist()):
            te_mask = lolo["fold_id"] == fid
            folds.append((f"fold_{fid}", lolo.loc[~te_mask].copy(), lolo.loc[te_mask].copy()))
        return folds
    raise ValueError(f"Unknown benchmark: {benchmark}")


def run_benchmark_model(
    benchmark: str,
    model_name: str,
    cfg: dict,
    store: G2FDataStore,
    results_dir: Path,
    device_mode: str = "auto",
) -> dict:
    feat_cfg = cfg["features"]
    seed = int(cfg["seed"])
    folds = get_folds(benchmark, store)

    oof_parts: list[pd.DataFrame] = []
    fold_infos: list[dict] = []
    t0 = time.perf_counter()

    for fold_idx, (fold_label, tr_df, te_df) in enumerate(folds):
        tr_df = tr_df.reset_index(drop=True)
        te_df = te_df.reset_index(drop=True)

        builder = FoldFeatureBuilder(
            n_g_pcs=feat_cfg["n_g_pcs"],
            n_ec_pcs=feat_cfg["n_ec_pcs"],
            gxe_g_pcs=feat_cfg["gxe_g_pcs"],
            gxe_e_pcs=feat_cfg["gxe_e_pcs"],
            seed=seed + fold_idx,
        ).fit(tr_df, store)

        inner_val_mask = make_inner_val_mask(
            tr_df, val_frac=float(feat_cfg["inner_val_frac"]), seed=seed + fold_idx
        )
        model = build_model(model_name, cfg, device_mode=device_mode)
        f_t0 = time.perf_counter()
        y_pred, f_info = model.fit_predict(tr_df, te_df, inner_val_mask, builder, store)
        f_sec = round(time.perf_counter() - f_t0, 2)

        f_info["fold"] = fold_label
        f_info["fit_sec"] = f_sec
        fold_infos.append(f_info)

        keep_cols = ["Env", "Hybrid", "Year", "Location", "cv_regime", "Yield_Mg_ha"]
        out_fold = te_df[[c for c in keep_cols if c in te_df.columns]].copy()
        out_fold["y_pred"] = y_pred
        oof_parts.append(out_fold)
        print(f"  [{benchmark} | {model_name}] {fold_label} done in {f_sec:.1f}s")

    total_sec = round(time.perf_counter() - t0, 2)
    oof_df = pd.concat(oof_parts, ignore_index=True)

    summary, per_env_df = evaluate_predictions(oof_df, min_env_n=5)
    summary["benchmark"] = benchmark
    summary["model"] = model_name
    summary["fit_time_sec"] = total_sec
    summary["fold_details"] = fold_infos

    out_dir = results_dir / benchmark
    out_dir.mkdir(parents=True, exist_ok=True)
    oof_df.to_parquet(out_dir / f"{model_name}_oof_preds.parquet", index=False)
    per_env_df.to_csv(out_dir / f"{model_name}_per_env_metrics.csv", index=False)
    (out_dir / f"{model_name}_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    by_reg = summary.get("by_regime", {})
    cv0_r = by_reg.get("CV0_seenG_newE", {}).get("mean_env_r")
    cv00_r = by_reg.get("CV00_newG_newE", {}).get("mean_env_r")

    return {
        "benchmark": benchmark,
        "model": model_name,
        "mean_env_r": round(summary["mean_env_r"], 4),
        "std_env_r": round(summary["std_env_r"], 4),
        "mean_env_spearman": round(summary["mean_env_spearman"], 4),
        "mean_env_rmse": round(summary["mean_env_rmse"], 4),
        "global_r": round(summary["global_r"], 4),
        "global_rmse": round(summary["global_rmse"], 4),
        "ndcg_at_10": round(summary["mean_ndcg_at_10"], 4),
        "top10_hit_rate": round(summary["mean_top10_hit_rate"], 4),
        "CV0_env_r": round(cv0_r, 4) if cv0_r is not None and np.isfinite(cv0_r) else None,
        "CV00_env_r": round(cv00_r, 4) if cv00_r is not None and np.isfinite(cv00_r) else None,
        "fit_time_sec": total_sec,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Run G2F Maize GxE baseline models.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(__file__).resolve().parents[1] / "configs/baseline_config.yaml",
    )
    parser.add_argument(
        "--models",
        nargs="+",
        default=["egblup", "lightgbm", "catboost", "mlp"],
        choices=["egblup", "lightgbm", "catboost", "mlp"],
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=["prospective_2024", "loyo", "lolo"],
        choices=["prospective_2024", "loyo", "lolo"],
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cpu", "dml"],
    )
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    results_dir = Path(cfg["paths"]["results_dir"])
    results_dir.mkdir(parents=True, exist_ok=True)

    print("Loading G2FDataStore...")
    store = G2FDataStore.load(cfg["paths"]["processed_dir"], cfg["paths"]["splits_dir"])

    rows: list[dict] = []
    # Merge with any existing summary rows for benchmarks/models not re-run in this invocation
    summary_csv = results_dir / "baseline_summary.csv"
    existing: dict[tuple[str, str], dict] = {}
    if summary_csv.exists():
        prev_df = pd.read_csv(summary_csv)
        for rec in prev_df.to_dict(orient="records"):
            existing[(str(rec["benchmark"]), str(rec["model"]))] = rec

    for benchmark in args.benchmarks:
        for model_name in args.models:
            print(f"\n=== Running {benchmark} :: {model_name} ===")
            rec = run_benchmark_model(
                benchmark, model_name, cfg, store, results_dir, device_mode=args.device
            )
            existing[(benchmark, model_name)] = rec

    ordered_rows = [
        existing[k]
        for k in sorted(existing.keys(), key=lambda x: (x[0], ["egblup", "lightgbm", "catboost", "mlp"].index(x[1]) if x[1] in ["egblup", "lightgbm", "catboost", "mlp"] else 99))
    ]
    summary_df = pd.DataFrame(ordered_rows)
    summary_df.to_csv(summary_csv, index=False)
    (results_dir / "baseline_summary.json").write_text(
        json.dumps(ordered_rows, indent=2), encoding="utf-8"
    )
    print("\n=== Baseline Summary ===")
    print(summary_df.to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
