"""Unified Full-Factorial Fusion Grid, Matched-Member Multi-Scale Control, and Conformal UQ (Vectorized)."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import rankdata

from src.conformal import (
    evaluate_intervals,
    fit_assign_climate_clusters,
    mondrian_regime_conformal_intervals,
    split_conformal_intervals,
)
from src.conformal_long import (
    _q_cols_for_alpha,
    cqr_intervals,
    mondrian_cqr_intervals,
    var_normalized_conformal_intervals,
)
from src.features import G2FDataStore
from src.metrics import evaluate_predictions
from src.run_fusion_benchmark import _combine_ortho, _simplex_normalize

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SEEDS = [42, 1042, 2042]
BENCHMARKS = ["prospective_2024", "lolo", "loyo"]
ALPHAS = [0.20, 0.10, 0.05]

CLASSICAL_SOURCES: dict[str, tuple[str, str]] = {
    "egblup": ("baselines", "egblup"),
    "lightgbm": ("baselines", "lightgbm"),
    "catboost": ("baselines", "catboost"),
    "mlp": ("baselines", "mlp"),
    "ortho_lgbm": ("ortho_gbdt", "ortho_lgbm"),
    "ortho_lgbm_s1tabicl": ("ortho_gbdt", "ortho_lgbm_s1tabicl"),
    "ortho_mm_lgbm": ("ortho_gbdt", "ortho_mm_lgbm"),
}

TIER_META = [
    ("1K", "1k", 1000, "long_context_1k"),
    ("3K", "3k", 3000, "long_context_3k"),
    ("10K", "10k", 10000, "long_context_10k"),
    ("25K", "25k", 25000, "long_context_25k"),
    ("50K", "50k", 50000, "long_context_50k"),
    ("Full", "full", 107941, "long_context"),
]

# 13 TabFM Sources
TABFM_SOURCES: list[dict] = [{"src_id": "none", "variant": "none", "context_label": "None", "context_rows": 0, "tier_slug": "none"}]
for variant, model_name in [("ts", "tabicl_twostage_ortho"), ("mm", "tabicl_multimodal_ortho")]:
    for ctx_label, tier_slug, ctx_rows, s42_dir in TIER_META:
        TABFM_SOURCES.append(
            {
                "src_id": f"{variant}_{tier_slug}",
                "variant": variant,
                "model_name": model_name,
                "context_label": ctx_label,
                "tier_slug": tier_slug,
                "context_rows": ctx_rows,
                "s42_dir": s42_dir,
            }
        )

# 9 Classical / Control Targets
FUSION_TARGETS: list[tuple[str, list[str]]] = [
    ("none", []),
    ("plus_lgbm", ["lightgbm"]),
    ("plus_egblup", ["egblup"]),
    ("plus_catboost", ["catboost"]),
    ("plus_mlp", ["mlp"]),
    ("plus_lgbm_egblup", ["lightgbm", "egblup"]),
    ("plus_all_4_baselines", ["egblup", "lightgbm", "catboost", "mlp"]),
    ("plus_ortho_lgbm_s1tabicl", ["ortho_lgbm_s1tabicl"]),
    ("plus_ortho_lgbm_egblup", ["ortho_lgbm_s1tabicl", "egblup"]),
]


def _resolve_tabfm_path(results_root: Path, src_spec: dict, seed: int, benchmark: str) -> Path:
    if seed == 42:
        return results_root / src_spec["s42_dir"] / benchmark / f"{src_spec['model_name']}_oof_preds.parquet"
    return (
        results_root
        / "multiseed"
        / f"seed_{seed}"
        / f"tier_{src_spec['tier_slug']}"
        / benchmark
        / f"{src_spec['model_name']}_oof_preds.parquet"
    )


def _precompute_group_eval(df: pd.DataFrame, y_true: np.ndarray, min_env_n: int = 5) -> dict:
    """Precompute per-Env index slices, normalized targets, ranks, and ideal DCG@10 for fast exact metrics."""
    env_arr = df["Env"].astype(str).to_numpy()
    uniq_envs = sorted(pd.unique(env_arr).tolist())
    # Group indices quickly via argsort
    order = np.argsort(env_arr, kind="mergesort")
    sorted_envs = env_arr[order]
    starts = np.flatnonzero(np.concatenate(([True], sorted_envs[1:] != sorted_envs[:-1])))
    ends = np.concatenate((starts[1:], [len(order)]))

    eval_envs: list[str] = []
    slices: list[np.ndarray] = []
    yt_list: list[np.ndarray] = []
    yt_c_norm: list[np.ndarray] = []
    yt_const: list[bool] = []
    rt_c_norm: list[np.ndarray] = []
    rt_const: list[bool] = []
    rel_list: list[np.ndarray] = []
    idcg_list: list[float] = []
    discounts = 1.0 / np.log2(np.arange(2, 12, dtype=np.float64))

    for s, e in zip(starts, ends):
        if (e - s) < min_env_n:
            continue
        idx = order[s:e]
        yt = y_true[idx]
        eval_envs.append(str(sorted_envs[s]))
        slices.append(idx)
        yt_list.append(yt)

        yc = yt - yt.mean()
        yn = float(np.sqrt(np.dot(yc, yc)))
        if yn < 1e-12:
            yt_const.append(True)
            yt_c_norm.append(yc)
        else:
            yt_const.append(False)
            yt_c_norm.append(yc / yn)

        rt = rankdata(yt)
        rc = rt - rt.mean()
        rn = float(np.sqrt(np.dot(rc, rc)))
        if rn < 1e-12:
            rt_const.append(True)
            rt_c_norm.append(rc)
        else:
            rt_const.append(False)
            rt_c_norm.append(rc / rn)

        rel = yt - float(yt.min()) + 1e-6
        rel_list.append(rel)
        k = min(10, len(rel))
        top_rel = np.sort(rel)[::-1][:k]
        idcg_list.append(float(np.dot(top_rel, discounts[:k])))

    return {
        "envs": eval_envs,
        "slices": slices,
        "yt_list": yt_list,
        "yt_c_norm": yt_c_norm,
        "yt_const": yt_const,
        "rt_c_norm": rt_c_norm,
        "rt_const": rt_const,
        "rel_list": rel_list,
        "idcg_list": idcg_list,
        "discounts": discounts,
    }


def _fast_eval_subset(eval_ctx: dict, y_pred: np.ndarray, full_metrics: bool = True) -> tuple[dict, pd.DataFrame | None]:
    """Exact vectorized computation matching src.metrics.evaluate_predictions."""
    slices = eval_ctx["slices"]
    n_envs = len(slices)
    if n_envs == 0:
        return {"mean_env_r": float("nan"), "std_env_r": float("nan"), "mean_env_spearman": float("nan"), "mean_env_rmse": float("nan"), "mean_ndcg_at_10": float("nan")}, None

    pr_arr = np.empty(n_envs, dtype=np.float64)
    sp_arr = np.empty(n_envs, dtype=np.float64) if full_metrics else None
    rmse_arr = np.empty(n_envs, dtype=np.float64) if full_metrics else None
    ndcg_arr = np.empty(n_envs, dtype=np.float64) if full_metrics else None
    discounts = eval_ctx["discounts"]

    for i, idx in enumerate(slices):
        yp = y_pred[idx]
        if eval_ctx["yt_const"][i]:
            pr_arr[i] = 0.0
        else:
            yp_c = yp - yp.mean()
            yp_n = float(np.sqrt(np.dot(yp_c, yp_c)))
            pr_arr[i] = 0.0 if yp_n < 1e-12 else float(np.dot(eval_ctx["yt_c_norm"][i], yp_c) / yp_n)

        if full_metrics:
            diff = eval_ctx["yt_list"][i] - yp
            rmse_arr[i] = float(np.sqrt(np.mean(diff * diff)))
            if eval_ctx["rt_const"][i] or np.std(yp) < 1e-12:
                sp_arr[i] = 0.0
            else:
                rp = rankdata(yp)
                rpc = rp - rp.mean()
                rpn = float(np.sqrt(np.dot(rpc, rpc)))
                sp_arr[i] = 0.0 if rpn < 1e-12 else float(np.dot(eval_ctx["rt_c_norm"][i], rpc) / rpn)

            k = min(10, len(yp))
            # Sort indices descending by y_pred (tie-handling matches sklearn approx within 1e-5 for continuous floats)
            top_idx = np.argsort(-yp, kind="mergesort")[:k]
            dcg = float(np.dot(eval_ctx["rel_list"][i][top_idx], discounts[:k]))
            idcg = eval_ctx["idcg_list"][i]
            ndcg_arr[i] = dcg / idcg if idcg > 1e-12 else 0.0

    summ = {
        "mean_env_r": float(pr_arr.mean()),
        "std_env_r": float(pr_arr.std(ddof=1)) if n_envs > 1 else 0.0,
    }
    pe_df = None
    if full_metrics:
        summ["mean_env_spearman"] = float(sp_arr.mean())
        summ["mean_env_rmse"] = float(rmse_arr.mean())
        summ["mean_ndcg_at_10"] = float(ndcg_arr.mean())
        pe_df = pd.DataFrame(
            {
                "Env": eval_ctx["envs"],
                "n": [len(s) for s in slices],
                "pearson_r": pr_arr,
                "spearman_r": sp_arr,
                "rmse": rmse_arr,
                "ndcg_at_10": ndcg_arr,
            }
        )
    return summ, pe_df


def _fast_evaluate_predictions(bdata: dict, y_pred: np.ndarray) -> tuple[dict, pd.DataFrame]:
    yp64 = np.asarray(y_pred, dtype=np.float64)
    yt = bdata["y_true"]
    yc = yt - yt.mean()
    pc = yp64 - yp64.mean()
    denom = float(np.sqrt(np.dot(yc, yc) * np.dot(pc, pc)))
    global_r = 0.0 if denom < 1e-12 else float(np.dot(yc, pc) / denom)
    global_rmse = float(np.sqrt(np.mean((yt - yp64) ** 2)))

    summ, pe_df = _fast_eval_subset(bdata["eval_all"], yp64, full_metrics=True)
    summ["global_r"] = global_r
    summ["global_rmse"] = global_rmse

    by_reg = {}
    for reg_name, reg_ctx in bdata["eval_by_regime"].items():
        r_sub, _ = _fast_eval_subset(reg_ctx, yp64, full_metrics=False)
        by_reg[reg_name] = r_sub
    summ["by_regime"] = by_reg
    assert pe_df is not None
    return summ, pe_df


def _prepare_decomp_data(df_ref: pd.DataFrame, preds: dict[str, np.ndarray], benchmark: str, store: G2FDataStore) -> dict:
    if benchmark == "loyo":
        fold_key = df_ref["Year"].astype(int).to_numpy()
    elif benchmark == "lolo":
        fmap = store.lolo_splits[["Env", "Hybrid", "fold_id"]].drop_duplicates(subset=["Env", "Hybrid"])
        fmap["Env"] = fmap["Env"].astype(str)
        fmap["Hybrid"] = fmap["Hybrid"].astype(str)
        merged = df_ref[["Env", "Hybrid"]].merge(fmap, on=["Env", "Hybrid"], how="left")
        if merged["fold_id"].isna().any():
            raise AssertionError("Unmatched LOLO fold_id rows")
        fold_key = merged["fold_id"].astype(int).to_numpy()
    else:
        fold_key = np.full(len(df_ref), 2024, dtype=int)

    env_codes, _ = pd.factorize(df_ref["Env"], sort=True)
    n_envs = int(env_codes.max()) + 1
    y_true = df_ref["Yield_Mg_ha"].to_numpy(dtype=np.float64)
    env_slices = [np.flatnonzero(env_codes == e) for e in range(n_envs)]
    env_y_mean = np.array([float(y_true[idx].mean()) for idx in env_slices], dtype=np.float64)
    y_centered = y_true - env_y_mean[env_codes]

    mu_by_row: dict[str, np.ndarray] = {}
    delta_by_row: dict[str, np.ndarray] = {}
    mu_by_env: dict[str, np.ndarray] = {}
    model_names = list(preds.keys())
    name_to_idx = {m: i for i, m in enumerate(model_names)}
    n_models = len(model_names)

    for alias, yp in preds.items():
        m_env = np.array([float(yp[idx].mean()) for idx in env_slices], dtype=np.float64)
        mu_row = m_env[env_codes]
        mu_by_env[alias] = m_env
        mu_by_row[alias] = mu_row
        delta_by_row[alias] = yp - mu_row

    # Precompute sufficient statistics (A_full[e, m], G_full[e, m, m]) ONCE per benchmark for instant SLSQP!
    env_len = np.array([len(idx) for idx in env_slices], dtype=int)
    env_yc_list = [y_centered[idx] for idx in env_slices]
    env_yc_ss = np.array([float(np.sum((yc - yc.mean()) ** 2)) for yc in env_yc_list], dtype=np.float64)
    valid_env_mask = (env_len >= 5) & (env_yc_ss > 1e-12)

    A_full = np.zeros((n_envs, n_models), dtype=np.float64)
    G_full = np.zeros((n_envs, n_models, n_models), dtype=np.float64)
    for e_idx in np.flatnonzero(valid_env_mask):
        row_idx = env_slices[e_idx]
        yc = env_yc_list[e_idx]
        yc_c = yc - yc.mean()
        yc_n = yc_c / np.sqrt(np.dot(yc_c, yc_c))
        D = np.column_stack([delta_by_row[m][row_idx] for m in model_names])
        D = D - D.mean(axis=0, keepdims=True)
        A_full[e_idx] = D.T @ yc_n
        G_full[e_idx] = D.T @ D

    eval_all = _precompute_group_eval(df_ref, y_true, min_env_n=5)
    eval_by_regime: dict[str, dict] = {}
    if "cv_regime" in df_ref.columns:
        reg_arr = df_ref["cv_regime"].astype(str).to_numpy()
        for reg_name in sorted(pd.unique(reg_arr).tolist()):
            sub_idx = np.flatnonzero(reg_arr == reg_name)
            sub_df = df_ref.iloc[sub_idx].reset_index(drop=True)
            sub_ctx = _precompute_group_eval(sub_df, y_true[sub_idx], min_env_n=5)
            # Map local slice indices back to full-benchmark indices
            sub_ctx["slices"] = [sub_idx[sl] for sl in sub_ctx["slices"]]
            eval_by_regime[reg_name] = sub_ctx

    return {
        "df": df_ref,
        "y_true": y_true,
        "preds": preds,
        "mu_by_row": mu_by_row,
        "delta_by_row": delta_by_row,
        "mu_by_env": mu_by_env,
        "env_y_mean": env_y_mean,
        "env_fold": np.array([int(fold_key[idx[0]]) for idx in env_slices], dtype=int),
        "env_len": env_len,
        "valid_env_mask": valid_env_mask,
        "name_to_idx": name_to_idx,
        "A_full": A_full,
        "G_full": G_full,
        "eval_all": eval_all,
        "eval_by_regime": eval_by_regime,
        "fold_key": fold_key,
    }


def _fast_fit_ortho_simplex_weights(
    cal_data: dict,
    model_names: list[str],
    cal_env_mask: np.ndarray,
    reg_l2: float = 1e-3,
) -> tuple[np.ndarray, np.ndarray]:
    """Exact vectorized SLSQP with analytical gradients matching src.run_fusion_benchmark._fit_ortho_simplex_weights."""
    m = len(model_names)
    w_unif = np.full(m, 1.0 / m, dtype=np.float64)
    bounds = [(0.0, 1.0)] * m
    cons = ({"type": "eq", "fun": lambda w: float(np.sum(w) - 1.0), "jac": lambda w: np.ones(m, dtype=np.float64)},)

    # 1. Macro-Env simplex weights with analytical gradient
    mu_mat = np.column_stack([cal_data["mu_by_env"][name][cal_env_mask] for name in model_names])
    y_env = cal_data["env_y_mean"][cal_env_mask]
    n_e = float(len(y_env))

    def _env_obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        err = mu_mat @ w - y_env
        val = float(np.dot(err, err) / n_e + reg_l2 * np.sum((w - w_unif) ** 2))
        grad = (2.0 / n_e) * (mu_mat.T @ err) + 2.0 * reg_l2 * (w - w_unif)
        return val, grad

    res_env = minimize(_env_obj_grad, w_unif, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-9})
    w_env = _simplex_normalize(res_env.x if res_env.success else w_unif)

    # 2. Within-Env GxE simplex weights using precomputed sufficient statistics (A, G) + analytical gradient
    cal_env_ids = np.flatnonzero(cal_env_mask & cal_data["valid_env_mask"])
    if len(cal_env_ids) == 0:
        return w_env, w_unif

    midx = np.array([cal_data["name_to_idx"][name] for name in model_names], dtype=np.int64)
    A = cal_data["A_full"][cal_env_ids][:, midx]  # (E, m)
    G = cal_data["G_full"][cal_env_ids][:, midx][:, :, midx]  # (E, m, m)
    inv_E = 1.0 / float(len(cal_env_ids))

    def _gxe_obj_grad(w: np.ndarray) -> tuple[float, np.ndarray]:
        num = A @ w  # (E,)
        Gw = np.einsum("eij,j->ei", G, w)  # (E, m)
        den2 = np.einsum("ei,i->e", Gw, w)  # (E,)
        active = den2 > 1e-24
        r = np.zeros_like(num)
        grad_r = np.zeros_like(A)
        if active.any():
            den_a = np.sqrt(den2[active])
            r_a = num[active] / den_a
            r[active] = r_a
            grad_r[active] = (A[active] - (r_a / den2[active])[:, None] * Gw[active]) / den_a[:, None]
        val = float(-r.mean() + reg_l2 * np.sum((w - w_unif) ** 2))
        grad = -grad_r.sum(axis=0) * inv_E + 2.0 * reg_l2 * (w - w_unif)
        return val, grad

    # Single-model starts
    diag_G = np.diagonal(G, axis1=1, axis2=2)  # (E, m)
    single_r = np.where(diag_G > 1e-24, A / np.sqrt(np.maximum(diag_G, 1e-24)), 0.0).mean(axis=0)
    best_idx = int(np.argmax(single_r))
    starts = [w_unif, _simplex_normalize(np.eye(m)[best_idx] * 0.8 + w_unif * 0.2)]

    best_val = 1e18
    w_gxe = w_unif
    for x0 in starts:
        res_g = minimize(_gxe_obj_grad, x0, jac=True, method="SLSQP", bounds=bounds, constraints=cons, options={"maxiter": 200, "ftol": 1e-8})
        if res_g.fun < best_val:
            best_val = float(res_g.fun)
            w_gxe = _simplex_normalize(res_g.x)

    return w_env, w_gxe


def _load_seed_bundle(results_root: Path, store: G2FDataStore, seed: int) -> dict[str, dict]:
    data_by_bench: dict[str, dict] = {}
    for b in BENCHMARKS:
        ref_df: pd.DataFrame | None = None
        preds: dict[str, np.ndarray] = {}

        def _load_one(alias: str, path: Path) -> None:
            nonlocal ref_df
            if not path.exists():
                raise FileNotFoundError(f"Missing OOF parquet for {alias} on {b} (seed={seed}): {path}")
            df = pd.read_parquet(path)
            df["Env"] = df["Env"].astype(str)
            df["Hybrid"] = df["Hybrid"].astype(str)
            if ref_df is None:
                keep = [c for c in ["Env", "Hybrid", "Year", "Location", "cv_regime", "Yield_Mg_ha"] if c in df.columns]
                ref_df = df[keep].copy()
                if "cv_regime" in ref_df.columns:
                    ref_df["cv_regime"] = ref_df["cv_regime"].astype(str)
            else:
                if len(df) != len(ref_df):
                    raise AssertionError(f"Row mismatch {alias} on {b}: {len(df)} != {len(ref_df)}")
                if not ((df["Env"].to_numpy() == ref_df["Env"].to_numpy()).all() and (df["Hybrid"].to_numpy() == ref_df["Hybrid"].to_numpy()).all()):
                    raise AssertionError(f"(Env, Hybrid) order mismatch {alias} on {b}")
            yp = df["y_pred"].to_numpy(dtype=np.float64)
            if not np.isfinite(yp).all():
                raise AssertionError(f"Non-finite y_pred for {alias} on {b}")
            preds[alias] = yp

        for alias, (subdir, fname) in CLASSICAL_SOURCES.items():
            _load_one(alias, results_root / subdir / b / f"{fname}_oof_preds.parquet")
        for spec in TABFM_SOURCES:
            if spec["src_id"] == "none":
                continue
            _load_one(spec["src_id"], _resolve_tabfm_path(results_root, spec, seed, b))

        assert ref_df is not None
        data_by_bench[b] = _prepare_decomp_data(ref_df, preds, b, store)
    return data_by_bench


def _run_combo(
    data_by_bench: dict[str, dict],
    benchmark: str,
    model_list: list[str],
    primary_alias: str | None = None,
) -> dict:
    bdata = data_by_bench[benchmark]
    n_rows = len(bdata["df"])

    if len(model_list) == 1:
        yp_single = bdata["preds"][model_list[0]].astype(np.float32)
        summ, pe = _fast_evaluate_predictions(bdata, yp_single)
        res_single = {
            "summary": summ,
            "per_env": pe,
            "y_pred": yp_single,
            "tabfm_w_env": 1.0 if primary_alias else 0.0,
            "tabfm_w_gxe": 1.0 if primary_alias else 0.0,
            "weights_env": {model_list[0]: 1.0},
            "weights_gxe": {model_list[0]: 1.0},
        }
        return {"equal": res_single, "cross_fitted_ortho": res_single}

    yp_eq = np.mean(np.column_stack([bdata["preds"][m] for m in model_list]), axis=1).astype(np.float32)
    yp_ortho = np.empty(n_rows, dtype=np.float32)
    w_env_list, w_gxe_list = [], []

    if benchmark == "prospective_2024":
        loyo_data = data_by_bench["loyo"]
        all_envs = np.ones(len(loyo_data["env_y_mean"]), dtype=bool)
        w_env, w_gxe = _fast_fit_ortho_simplex_weights(loyo_data, model_list, all_envs)
        yp_ortho[:] = _combine_ortho(bdata, model_list, np.ones(n_rows, dtype=bool), w_env, w_gxe)
        w_env_list.append(w_env)
        w_gxe_list.append(w_gxe)
    else:
        for fk in sorted(np.unique(bdata["fold_key"]).tolist()):
            te_m = bdata["fold_key"] == fk
            cal_env_m = bdata["env_fold"] != fk
            w_env, w_gxe = _fast_fit_ortho_simplex_weights(bdata, model_list, cal_env_m)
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
        tabfm_w_env = 0.0
        tabfm_w_gxe = 0.0

    out = {}
    for mname, yp in [("equal", yp_eq), ("cross_fitted_ortho", yp_ortho)]:
        summ, pe = _fast_evaluate_predictions(bdata, yp)
        out[mname] = {
            "summary": summ,
            "per_env": pe,
            "y_pred": yp,
            "tabfm_w_env": tabfm_w_env if mname == "cross_fitted_ortho" else (round(1.0 / len(model_list), 4) if primary_alias else 0.0),
            "tabfm_w_gxe": tabfm_w_gxe if mname == "cross_fitted_ortho" else (round(1.0 / len(model_list), 4) if primary_alias else 0.0),
            "weights_env": {m: round(float(v), 4) for m, v in zip(model_list, mean_w_env)},
            "weights_gxe": {m: round(float(v), 4) for m, v in zip(model_list, mean_w_gxe)},
        }
    return out


def _eval_matched_multiscale_control(results_root: Path, store: G2FDataStore, out_dir: Path) -> pd.DataFrame:
    """Matched-member M=3 control: same-tier 3-seed (10Kx3..Fullx3) vs multi-scale 3-member."""
    needed = [("10K", "10k"), ("25K", "25k"), ("50K", "50k"), ("Full", "full")]
    ms_defs = [
        ("ms_10k_25k_50k", ["10k", "25k", "50k"], "multi_scale_M3"),
        ("ms_25k_50k_full", ["25k", "50k", "full"], "multi_scale_M3"),
        ("ms_10k_25k_full", ["10k", "25k", "full"], "multi_scale_M3"),
    ]
    rows: list[dict] = []
    pe_out_dir = out_dir / "multiscale_per_env"
    pe_out_dir.mkdir(parents=True, exist_ok=True)

    for variant, model_name in [("ts", "tabicl_twostage_ortho"), ("mm", "tabicl_multimodal_ortho")]:
        bench_preds: dict[str, dict[str, np.ndarray]] = {}
        bench_ref: dict[str, pd.DataFrame] = {}
        for b in BENCHMARKS:
            pdict: dict[str, np.ndarray] = {}
            ref_df = None
            for _, tslug, _, s42_dir in TIER_META:
                if tslug not in [x[1] for x in needed]:
                    continue
                src_spec = {"model_name": model_name, "tier_slug": tslug, "s42_dir": s42_dir}
                for seed in SEEDS:
                    df = pd.read_parquet(_resolve_tabfm_path(results_root, src_spec, seed, b))
                    df["Env"] = df["Env"].astype(str)
                    df["Hybrid"] = df["Hybrid"].astype(str)
                    if ref_df is None:
                        keep = [c for c in ["Env", "Hybrid", "Year", "Location", "cv_regime", "Yield_Mg_ha"] if c in df.columns]
                        ref_df = df[keep].copy()
                        if "cv_regime" in ref_df.columns:
                            ref_df["cv_regime"] = ref_df["cv_regime"].astype(str)
                    pdict[f"{tslug}_s{seed}"] = df["y_pred"].to_numpy(dtype=np.float64)
            assert ref_df is not None
            bench_ref[b] = ref_df
            bench_preds[b] = pdict

        data_by_bench = {b: _prepare_decomp_data(bench_ref[b], bench_preds[b], b, store) for b in BENCHMARKS}

        for ctx_label, tslug in needed:
            members = [f"{tslug}_s{s}" for s in SEEDS]
            cid = f"{variant}_{tslug}_3seed"
            for b in BENCHMARKS:
                res = _run_combo(data_by_bench, b, members)
                for mname in ("equal", "cross_fitted_ortho"):
                    summ = res[mname]["summary"]
                    pe = res[mname]["per_env"].sort_values("Env").reset_index(drop=True)
                    pe.to_csv(pe_out_dir / f"{b}__{cid}__{mname}.csv", index=False)
                    by_reg = summ.get("by_regime", {})
                    rows.append(
                        {
                            "benchmark": b,
                            "variant": variant,
                            "control_type": "same_tier_3seed_M3",
                            "combo_id": cid,
                            "label": f"{ctx_label}x3",
                            "method": mname,
                            "n_members": 3,
                            "mean_env_r": round(float(summ["mean_env_r"]), 4),
                            "mean_env_r_sd": 0.0,
                            "mean_env_rmse": round(float(summ["mean_env_rmse"]), 4),
                            "global_rmse": round(float(summ["global_rmse"]), 4),
                            "CV0_env_r": round(float(by_reg["CV0_seenG_newE"]["mean_env_r"]), 4),
                            "CV00_env_r": round(float(by_reg["CV00_newG_newE"]["mean_env_r"]), 4),
                        }
                    )

        for cid_base, tslugs, ctype in ms_defs:
            cid = f"{variant}_{cid_base}"
            for b in BENCHMARKS:
                for mname in ("equal", "cross_fitted_ortho"):
                    seed_summs = []
                    seed_pes = []
                    for s in SEEDS:
                        members = [f"{ts}_s{s}" for ts in tslugs]
                        res = _run_combo(data_by_bench, b, members)
                        seed_summs.append(res[mname]["summary"])
                        seed_pes.append(res[mname]["per_env"].sort_values("Env").reset_index(drop=True))
                    r_vals = np.array([float(sm["mean_env_r"]) for sm in seed_summs], dtype=np.float64)
                    ermse_vals = np.array([float(sm["mean_env_rmse"]) for sm in seed_summs], dtype=np.float64)
                    grmse_vals = np.array([float(sm["global_rmse"]) for sm in seed_summs], dtype=np.float64)
                    cv0_vals = np.array([float(sm["by_regime"]["CV0_seenG_newE"]["mean_env_r"]) for sm in seed_summs], dtype=np.float64)
                    cv00_vals = np.array([float(sm["by_regime"]["CV00_newG_newE"]["mean_env_r"]) for sm in seed_summs], dtype=np.float64)

                    pe_avg = seed_pes[0].copy()
                    pe_avg["pearson_r"] = np.column_stack([p["pearson_r"].to_numpy(dtype=np.float64) for p in seed_pes]).mean(axis=1)
                    pe_avg.to_csv(pe_out_dir / f"{b}__{cid}__{mname}.csv", index=False)
                    rows.append(
                        {
                            "benchmark": b,
                            "variant": variant,
                            "control_type": ctype,
                            "combo_id": cid,
                            "label": "+".join(ts.upper() for ts in tslugs),
                            "method": mname,
                            "n_members": 3,
                            "mean_env_r": round(float(r_vals.mean()), 4),
                            "mean_env_r_sd": round(float(r_vals.std(ddof=1)), 4),
                            "mean_env_rmse": round(float(ermse_vals.mean()), 4),
                            "global_rmse": round(float(grmse_vals.mean()), 4),
                            "CV0_env_r": round(float(cv0_vals.mean()), 4),
                            "CV00_env_r": round(float(cv00_vals.mean()), 4),
                        }
                    )

    df_ms = pd.DataFrame(rows)
    df_ms.to_csv(out_dir / "multiscale_vs_multiseed_control.csv", index=False)
    return df_ms


def _run_conformal_for_oof_dict(
    oof_by_bench: dict[str, pd.DataFrame],
    model_label: str,
    store: G2FDataStore,
    seed: int = 42,
) -> list[dict]:
    """Run leak-free Split CP, Mondrian Regime CP (+ native/CQR/VarCP if quantiles present)."""
    rows: list[dict] = []
    has_q = "q_0050" in oof_by_bench["loyo"].columns and "y_var" in oof_by_bench["loyo"].columns

    for b in BENCHMARKS:
        te_oof = oof_by_bench[b]
        if b == "prospective_2024":
            cal_oof = oof_by_bench["loyo"]
            cal_cl, te_cl = fit_assign_climate_clusters(cal_oof, te_oof, store.env_df, n_clusters=3, seed=seed)
            y_cal, yp_cal, reg_cal = cal_oof["Yield_Mg_ha"].to_numpy(), cal_oof["y_pred"].to_numpy(), cal_oof["cv_regime"].to_numpy()
            yp_te, reg_te = te_oof["y_pred"].to_numpy(), te_oof["cv_regime"].to_numpy()

            for alpha in ALPHAS:
                lo_s, hi_s, _ = split_conformal_intervals(y_cal, yp_cal, yp_te, alpha)
                lo_m, hi_m = mondrian_regime_conformal_intervals(y_cal, yp_cal, reg_cal, cal_cl, yp_te, reg_te, te_cl, alpha)
                pairs = [("split_cp", lo_s, hi_s), ("mondrian_regime_cp", lo_m, hi_m)]
                if has_q:
                    lo_col, hi_col = _q_cols_for_alpha(alpha)
                    ql_c, qh_c = cal_oof[lo_col].to_numpy(), cal_oof[hi_col].to_numpy()
                    ql_t, qh_t = te_oof[lo_col].to_numpy(), te_oof[hi_col].to_numpy()
                    lo_nat, hi_nat = np.minimum(ql_t, qh_t), np.maximum(ql_t, qh_t)
                    lo_cqr, hi_cqr, _ = cqr_intervals(y_cal, ql_c, qh_c, ql_t, qh_t, alpha)
                    lo_var, hi_var, _ = var_normalized_conformal_intervals(
                        y_cal, yp_cal, cal_oof["y_var"].to_numpy(), yp_te, te_oof["y_var"].to_numpy(), alpha
                    )
                    lo_mcqr, hi_mcqr = mondrian_cqr_intervals(
                        y_cal, ql_c, qh_c, reg_cal, cal_cl, ql_t, qh_t, reg_te, te_cl, alpha
                    )
                    pairs.extend([
                        ("tabicl_native_q", lo_nat, hi_nat),
                        ("tabicl_cqr", lo_cqr, hi_cqr),
                        ("tabicl_var_cp", lo_var, hi_var),
                        ("tabicl_mondrian_cqr", lo_mcqr, hi_mcqr),
                    ])
                for uq_name, lo, hi in pairs:
                    m = evaluate_intervals(te_oof, lo, hi, alpha=alpha, clusters=te_cl)
                    m.update({"benchmark": b, "model": model_label, "uq_method": uq_name})
                    rows.append(m)
        else:
            df = te_oof.copy()
            if b == "loyo":
                df["_fk"] = df["Year"].astype(int)
            else:
                fmap = store.lolo_splits[["Env", "Hybrid", "fold_id"]].drop_duplicates(subset=["Env", "Hybrid"])
                fmap["Env"] = fmap["Env"].astype(str)
                fmap["Hybrid"] = fmap["Hybrid"].astype(str)
                df = df.merge(fmap, on=["Env", "Hybrid"], how="left")
                df["_fk"] = df["fold_id"].astype(int)

            fold_vals = sorted(df["_fk"].unique().tolist())
            fcache = {}
            full_cl = np.empty(len(df), dtype=np.int32)
            for fk in fold_vals:
                te_m = (df["_fk"] == fk).to_numpy()
                cl_c, cl_t = fit_assign_climate_clusters(df.loc[~te_m], df.loc[te_m], store.env_df, n_clusters=3, seed=seed + int(fk))
                full_cl[te_m] = cl_t
                fcache[fk] = (te_m, cl_c, cl_t)

            y_all = df["Yield_Mg_ha"].to_numpy()
            yp_all = df["y_pred"].to_numpy()
            reg_all = df["cv_regime"].to_numpy()

            for alpha in ALPHAS:
                n = len(df)
                lo_s_a, hi_s_a = np.empty(n), np.empty(n)
                lo_m_a, hi_m_a = np.empty(n), np.empty(n)
                if has_q:
                    lo_col, hi_col = _q_cols_for_alpha(alpha)
                    ql_all, qh_all = df[lo_col].to_numpy(), df[hi_col].to_numpy()
                    yv_all = df["y_var"].to_numpy()
                    lo_nat_a, hi_nat_a = np.minimum(ql_all, qh_all), np.maximum(ql_all, qh_all)
                    lo_cqr_a, hi_cqr_a = np.empty(n), np.empty(n)
                    lo_var_a, hi_var_a = np.empty(n), np.empty(n)
                    lo_mcqr_a, hi_mcqr_a = np.empty(n), np.empty(n)

                for fk in fold_vals:
                    te_m, cl_c, cl_t = fcache[fk]
                    cal_m = ~te_m
                    lo_s, hi_s, _ = split_conformal_intervals(y_all[cal_m], yp_all[cal_m], yp_all[te_m], alpha)
                    lo_m, hi_m = mondrian_regime_conformal_intervals(
                        y_all[cal_m], yp_all[cal_m], reg_all[cal_m], cl_c, yp_all[te_m], reg_all[te_m], cl_t, alpha
                    )
                    lo_s_a[te_m], hi_s_a[te_m] = lo_s, hi_s
                    lo_m_a[te_m], hi_m_a[te_m] = lo_m, hi_m
                    if has_q:
                        lo_c, hi_c, _ = cqr_intervals(y_all[cal_m], ql_all[cal_m], qh_all[cal_m], ql_all[te_m], qh_all[te_m], alpha)
                        lo_v, hi_v, _ = var_normalized_conformal_intervals(
                            y_all[cal_m], yp_all[cal_m], yv_all[cal_m], yp_all[te_m], yv_all[te_m], alpha
                        )
                        lo_mc, hi_mc = mondrian_cqr_intervals(
                            y_all[cal_m], ql_all[cal_m], qh_all[cal_m], reg_all[cal_m], cl_c, ql_all[te_m], qh_all[te_m], reg_all[te_m], cl_t, alpha
                        )
                        lo_cqr_a[te_m], hi_cqr_a[te_m] = lo_c, hi_c
                        lo_var_a[te_m], hi_var_a[te_m] = lo_v, hi_v
                        lo_mcqr_a[te_m], hi_mcqr_a[te_m] = lo_mc, hi_mc

                pairs = [("split_cp", lo_s_a, hi_s_a), ("mondrian_regime_cp", lo_m_a, hi_m_a)]
                if has_q:
                    pairs.extend([
                        ("tabicl_native_q", lo_nat_a, hi_nat_a),
                        ("tabicl_cqr", lo_cqr_a, hi_cqr_a),
                        ("tabicl_var_cp", lo_var_a, hi_var_a),
                        ("tabicl_mondrian_cqr", lo_mcqr_a, hi_mcqr_a),
                    ])
                for uq_name, lo, hi in pairs:
                    m = evaluate_intervals(df, lo, hi, alpha=alpha, clusters=full_cl)
                    m.update({"benchmark": b, "model": model_label, "uq_method": uq_name})
                    rows.append(m)
    return rows


def main() -> int:
    parser = argparse.ArgumentParser(description="Run unified full-factorial fusion grid + controls + conformal UQ.")
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    args = parser.parse_args()

    t_start = time.perf_counter()
    results_root = args.project_root.resolve() / "results"
    out_dir = results_root / "unified_fusion"
    pe_dir = out_dir / "per_env_seed_mean"
    oof_dir = out_dir / "oof_seed_avg"
    out_dir.mkdir(parents=True, exist_ok=True)
    pe_dir.mkdir(parents=True, exist_ok=True)
    oof_dir.mkdir(parents=True, exist_ok=True)

    store = G2FDataStore.load(args.project_root.resolve() / "data/processed", args.project_root.resolve() / "data/processed/splits")

    # Build combo catalog (13 * 9 - 1 = 116 combos)
    combos: list[dict] = []
    for src in TABFM_SOURCES:
        for tgt_name, base_list in FUSION_TARGETS:
            if src["src_id"] == "none" and tgt_name == "none":
                continue
            src_id = src["src_id"]
            models = ([src_id] if src_id != "none" else []) + base_list
            combos.append(
                {
                    "combo_id": f"{src_id}__{tgt_name}",
                    "tabfm_src": src_id,
                    "tabfm_variant": src["variant"],
                    "context_label": src["context_label"],
                    "tier_slug": src["tier_slug"],
                    "context_rows": src["context_rows"],
                    "target": tgt_name,
                    "primary_alias": None if src_id == "none" else src_id,
                    "models": models,
                }
            )

    per_seed_rows: list[dict] = []
    weights_out: dict[str, dict] = {}
    pe_store: dict[tuple[str, str, str], list[pd.DataFrame]] = {}
    oof_pred_store: dict[tuple[str, str, str], list[np.ndarray]] = {}
    ref_dfs: dict[str, pd.DataFrame] = {}

    KEY_OOF_COMBOS = {
        "none__plus_all_4_baselines",
        "none__plus_lgbm_egblup",
        "ts_full__plus_lgbm_egblup",
        "ts_full__plus_all_4_baselines",
        "mm_full__plus_all_4_baselines",
        "ts_full__plus_ortho_lgbm_s1tabicl",
        "ts_25k__plus_all_4_baselines",
        "ts_50k__plus_all_4_baselines",
        "ts_25k__plus_lgbm_egblup",
        "ts_50k__plus_lgbm_egblup",
    }

    none_cache: dict[tuple[str, str], dict] = {}
    for seed in SEEDS:
        ts0 = time.perf_counter()
        print(f"Loading aligned OOFs for seed={seed}...", flush=True)
        data_by_bench = _load_seed_bundle(results_root, store, seed)
        if not ref_dfs:
            ref_dfs = {b: data_by_bench[b]["df"] for b in BENCHMARKS}
            # Self-test fast evaluator equivalence against src.metrics.evaluate_predictions on seed 42
            df_chk = ref_dfs["prospective_2024"].copy()
            df_chk["y_pred"] = data_by_bench["prospective_2024"]["preds"]["ts_full"]
            ref_sum, _ = evaluate_predictions(df_chk, min_env_n=5)
            fast_sum, _ = _fast_evaluate_predictions(data_by_bench["prospective_2024"], df_chk["y_pred"].to_numpy())
            diff_r = abs(ref_sum["mean_env_r"] - fast_sum["mean_env_r"])
            diff_rmse = abs(ref_sum["mean_env_rmse"] - fast_sum["mean_env_rmse"])
            diff_ndcg = abs(ref_sum["mean_ndcg_at_10"] - fast_sum["mean_ndcg_at_10"])
            assert diff_r < 1e-6 and diff_rmse < 1e-6 and diff_ndcg < 1e-4, f"Fast eval drift: {diff_r}, {diff_rmse}, {diff_ndcg}"
            print(f"  Verified fast evaluator exactness (dr={diff_r:.2e}, drmse={diff_rmse:.2e}, dndcg={diff_ndcg:.2e})", flush=True)

        for b in BENCHMARKS:
            tb0 = time.perf_counter()
            for spec in combos:
                cid = spec["combo_id"]
                if spec["tabfm_src"] == "none":
                    if (b, cid) not in none_cache:
                        none_cache[(b, cid)] = _run_combo(data_by_bench, b, spec["models"], primary_alias=None)
                    res = none_cache[(b, cid)]
                else:
                    res = _run_combo(data_by_bench, b, spec["models"], primary_alias=spec["primary_alias"])

                if seed == 42:
                    weights_out.setdefault(cid, {})[b] = {
                        "models": spec["models"],
                        "w_env": res["cross_fitted_ortho"]["weights_env"],
                        "w_gxe": res["cross_fitted_ortho"]["weights_gxe"],
                    }

                for mname in ("equal", "cross_fitted_ortho"):
                    summ = res[mname]["summary"]
                    by_reg = summ.get("by_regime", {})
                    per_seed_rows.append(
                        {
                            "seed": seed,
                            "benchmark": b,
                            "combo_id": cid,
                            "tabfm_src": spec["tabfm_src"],
                            "tabfm_variant": spec["tabfm_variant"],
                            "context_label": spec["context_label"],
                            "context_rows": spec["context_rows"],
                            "target": spec["target"],
                            "fusion_method": mname,
                            "n_models": len(spec["models"]),
                            "mean_env_r": round(float(summ["mean_env_r"]), 4),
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
                        }
                    )
                    pe_store.setdefault((b, cid, mname), []).append(res[mname]["per_env"].sort_values("Env").reset_index(drop=True))
                    if cid in KEY_OOF_COMBOS:
                        oof_pred_store.setdefault((b, cid, mname), []).append(res[mname]["y_pred"])
            print(f"  [seed={seed} | {b}] 116 combos done in {time.perf_counter() - tb0:.1f}s", flush=True)
        print(f"Finished seed={seed} in {time.perf_counter() - ts0:.1f}s", flush=True)

    df_ps = pd.DataFrame(per_seed_rows)

    for (b, cid, mname), pe_list in pe_store.items():
        pe_base = pe_list[0].copy()
        r_mat = np.column_stack([p["pearson_r"].to_numpy(dtype=np.float64) for p in pe_list])
        pe_base["pearson_r"] = r_mat.mean(axis=1)
        pe_base["pearson_r_sd"] = r_mat.std(axis=1, ddof=1)
        pe_base.to_csv(pe_dir / f"{b}__{cid}__{mname}.csv", index=False)

    conformal_oofs: dict[str, dict[str, pd.DataFrame]] = {}
    for (b, cid, mname), yp_list in oof_pred_store.items():
        df_o = ref_dfs[b].copy()
        df_o["y_pred"] = np.column_stack(yp_list).mean(axis=1).astype(np.float32)
        df_o.to_parquet(oof_dir / f"{b}__{cid}__{mname}_oof.parquet", index=False)
        conformal_oofs.setdefault(f"{cid}__{mname}", {})[b] = df_o

    grp_cols = ["benchmark", "combo_id", "tabfm_src", "tabfm_variant", "context_label", "context_rows", "target", "fusion_method", "n_models"]
    agg_spec = {
        "mean_env_r": ["mean", "std"],
        "mean_env_spearman": ["mean"],
        "mean_env_rmse": ["mean", "std"],
        "global_r": ["mean"],
        "global_rmse": ["mean", "std"],
        "ndcg_at_10": ["mean"],
        "CV0_env_r": ["mean"],
        "CV00_env_r": ["mean"],
        "tabfm_w_env_mean": ["mean"],
        "tabfm_w_gxe_mean": ["mean"],
    }
    g = df_ps.groupby(grp_cols, as_index=False, sort=False).agg(agg_spec)
    g.columns = [
        f"{c[0]}_{c[1]}" if c[1] in ("mean", "std") else c[0]
        for c in g.columns.to_flat_index()
    ]
    g = g.rename(
        columns={
            "mean_env_spearman_mean": "mean_env_spearman",
            "global_r_mean": "global_r",
            "ndcg_at_10_mean": "ndcg_at_10",
            "CV0_env_r_mean": "CV0_env_r",
            "CV00_env_r_mean": "CV00_env_r",
        }
    )
    for col in g.select_dtypes(include=[np.number]).columns:
        if col not in ("context_rows", "n_models"):
            g[col] = g[col].round(4)

    ref_all4 = g[g["combo_id"] == "none__plus_all_4_baselines"].set_index(["benchmark", "fusion_method"])["mean_env_r_mean"].to_dict()
    ref_olgbm = g[g["combo_id"] == "none__plus_ortho_lgbm_s1tabicl"].set_index(["benchmark", "fusion_method"])["mean_env_r_mean"].to_dict()
    g["ref_all_4_baselines_r"] = [round(ref_all4[(b, m)], 4) for b, m in zip(g["benchmark"], g["fusion_method"])]
    g["delta_vs_all_4_baselines"] = (g["mean_env_r_mean"] - g["ref_all_4_baselines_r"]).round(4)
    g["ref_ortho_lgbm_s1tabicl_r"] = [round(ref_olgbm[(b, m)], 4) for b, m in zip(g["benchmark"], g["fusion_method"])]
    g["delta_vs_ortho_lgbm_s1tabicl"] = (g["mean_env_r_mean"] - g["ref_ortho_lgbm_s1tabicl_r"]).round(4)

    df_ps.to_csv(out_dir / "unified_fusion_grid_per_seed.csv", index=False)
    g.to_csv(out_dir / "unified_fusion_grid_summary.csv", index=False)
    (out_dir / "unified_fusion_grid_summary.json").write_text(json.dumps(g.to_dict(orient="records"), indent=2), encoding="utf-8")
    (out_dir / "unified_fusion_weights.json").write_text(json.dumps(weights_out, indent=2), encoding="utf-8")
    print(f"Saved {len(g)} unified fusion summary rows in {time.perf_counter() - t_start:.1f}s", flush=True)

    # Matched-member multi-scale vs multi-seed control
    t_ms = time.perf_counter()
    df_ms = _eval_matched_multiscale_control(results_root, store, out_dir)
    print(f"Saved {len(df_ms)} matched-member multi-scale control rows in {time.perf_counter() - t_ms:.1f}s", flush=True)

    # Unified Conformal UQ Table
    t_uq = time.perf_counter()
    uq_targets: list[tuple[str, dict[str, pd.DataFrame]]] = []
    for label, (subdir, fname) in CLASSICAL_SOURCES.items():
        uq_targets.append((label, {b: pd.read_parquet(results_root / subdir / b / f"{fname}_oof_preds.parquet") for b in BENCHMARKS}))
    for model_name, label in [
        ("tabicl_full_raw", "tabicl_full_raw@Full"),
        ("tabicl_twostage_ortho", "ts@Full"),
        ("tabicl_multimodal_ortho", "mm@Full"),
    ]:
        uq_targets.append(
            (label, {b: pd.read_parquet(results_root / "multiseed/seed_avg" / b / f"{model_name}__full_oof_preds.parquet") for b in BENCHMARKS})
        )
    for cid in [
        "none__plus_all_4_baselines",
        "ts_25k__plus_all_4_baselines",
        "ts_50k__plus_all_4_baselines",
        "ts_full__plus_lgbm_egblup",
        "ts_full__plus_all_4_baselines",
        "mm_full__plus_all_4_baselines",
        "ts_full__plus_ortho_lgbm_s1tabicl",
    ]:
        for mname in ("cross_fitted_ortho", "equal"):
            if mname == "equal" and cid not in ("none__plus_all_4_baselines", "ts_full__plus_all_4_baselines", "ts_full__plus_lgbm_egblup"):
                continue
            key = f"{cid}__{mname}"
            if key in conformal_oofs:
                uq_targets.append((key, conformal_oofs[key]))

    uq_rows: list[dict] = []
    for label, omap in uq_targets:
        for b in BENCHMARKS:
            omap[b]["Env"] = omap[b]["Env"].astype(str)
            omap[b]["Hybrid"] = omap[b]["Hybrid"].astype(str)
            if "cv_regime" in omap[b].columns:
                omap[b]["cv_regime"] = omap[b]["cv_regime"].astype(str)
        uq_rows.extend(_run_conformal_for_oof_dict(omap, label, store, seed=42))

    df_uq = pd.DataFrame(uq_rows)
    uq_cols = [
        "benchmark", "model", "uq_method", "nominal", "picp", "coverage_gap",
        "mpiw", "winkler_score", "cv0_picp", "cv00_picp", "worst_cluster_picp", "worst_env_picp", "n_rows",
    ]
    df_uq = df_uq[[c for c in uq_cols if c in df_uq.columns]]
    df_uq.to_csv(out_dir / "unified_conformal_summary.csv", index=False)
    print(f"Saved {len(df_uq)} unified conformal rows in {time.perf_counter() - t_uq:.1f}s (total {time.perf_counter() - t_start:.1f}s)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
