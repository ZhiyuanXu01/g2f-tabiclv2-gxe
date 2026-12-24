"""Option-B same-architecture climate-cluster retrieval vs nested stratified sampling gate probe."""

from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_EXE = PROJECT_ROOT / ".venv_rocm/Scripts/python.exe"
CFG_PATH = PROJECT_ROOT / "configs/long_context_rocm_108k.yaml"
OUT_ROOT = PROJECT_ROOT / "results/retrieval_probe"
CACHE_DIR = PROJECT_ROOT / ".fold_cache"
K_LIST = [1000, 3000, 10000, 25000]
MODES = ["nested_stratified", "climate_retrieval"]


def _build_env() -> dict[str, str]:
    env = os.environ.copy()
    env["TEMP"] = str(PROJECT_ROOT / ".tmp")
    env["TMP"] = str(PROJECT_ROOT / ".tmp")
    env["HF_HOME"] = str(PROJECT_ROOT / ".hf_cache")
    env["HUGGINGFACE_HUB_CACHE"] = str(PROJECT_ROOT / ".hf_cache/hub")
    env["TABPFN_MODEL_CACHE_DIR"] = str(PROJECT_ROOT / ".hf_cache/tabpfn")
    env["MIOPEN_USER_DB_PATH"] = str(PROJECT_ROOT / ".miopen_cache/userdb")
    env["MIOPEN_CUSTOM_CACHE_DIR"] = str(PROJECT_ROOT / ".miopen_cache/kernels")
    env["MIOPEN_LOG_LEVEL"] = "1"
    env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    env["PYTORCH_CUDA_ALLOC_CONF"] = ""
    env["PYTHONUNBUFFERED"] = "1"
    return env


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    CACHE_DIR.mkdir(parents=True, exist_ok=True)
    env = _build_env()
    records: list[dict] = []

    for mode in MODES:
        for k in K_LIST:
            rdir_24 = OUT_ROOT / f"{mode}_k{k}"
            t0 = time.perf_counter()
            subprocess.run(
                [
                    str(PYTHON_EXE),
                    "-u",
                    "-m",
                    "src.run_long_context",
                    "--project-root",
                    str(PROJECT_ROOT),
                    "--config",
                    str(CFG_PATH),
                    "--benchmarks",
                    "prospective_2024",
                    "--models",
                    "tabicl_twostage_ortho",
                    "--max-context-override",
                    str(k),
                    "--sampling-mode",
                    mode,
                    "--n-retrieval-clusters",
                    "6",
                    "--fold-cache-dir",
                    str(CACHE_DIR),
                    "--results-dir-override",
                    str(rdir_24),
                ],
                cwd=str(PROJECT_ROOT),
                env=env,
                check=True,
            )
            sec_24 = round(time.perf_counter() - t0, 2)
            s24 = json.loads((rdir_24 / "prospective_2024/tabicl_twostage_ortho_summary.json").read_text())

            # LOYO fold 9 (year_2023)
            rdir_l9 = OUT_ROOT / f"{mode}_k{k}"
            t1 = time.perf_counter()
            subprocess.run(
                [
                    str(PYTHON_EXE),
                    "-u",
                    "-m",
                    "src.run_long_context",
                    "--project-root",
                    str(PROJECT_ROOT),
                    "--config",
                    str(CFG_PATH),
                    "--benchmarks",
                    "loyo",
                    "--models",
                    "tabicl_twostage_ortho",
                    "--fold-indices",
                    "9",
                    "--max-context-override",
                    str(k),
                    "--sampling-mode",
                    mode,
                    "--n-retrieval-clusters",
                    "6",
                    "--fold-cache-dir",
                    str(CACHE_DIR),
                    "--results-dir-override",
                    str(rdir_l9),
                ],
                cwd=str(PROJECT_ROOT),
                env=env,
                check=True,
            )
            sec_l9 = round(time.perf_counter() - t1, 2)

            # Evaluate year_2023 fold parquet directly using evaluate_predictions
            from src.metrics import evaluate_predictions

            df_l9 = pd.read_parquet(rdir_l9 / "loyo/tabicl_twostage_ortho_folds/fold_year_2023.parquet")
            sl9, _ = evaluate_predictions(df_l9, min_env_n=5)
            by24 = s24.get("by_regime", {})
            byl9 = sl9.get("by_regime", {})

            rec = {
                "sampling_mode": mode,
                "k": int(k),
                "prosp2024_mean_env_r": round(float(s24["mean_env_r"]), 4),
                "prosp2024_cv00_r": round(float(by24["CV00_newG_newE"]["mean_env_r"]), 4),
                "prosp2024_sec": sec_24,
                "loyo_y2023_mean_env_r": round(float(sl9["mean_env_r"]), 4),
                "loyo_y2023_cv00_r": round(float(byl9["CV00_newG_newE"]["mean_env_r"]), 4),
                "loyo_y2023_sec": sec_l9,
                # 16 folds across 2024 (1) + LOLO (5) + LOYO (10)
                "projected_full_16folds_hours_1model": round((sec_l9 * 15.0 + sec_24) / 3600.0, 2),
            }
            records.append(rec)
            print("PROBE:", rec, flush=True)

    out_stats = PROJECT_ROOT / "results/stats/retrieval_gate_probe.json"
    out_stats.parent.mkdir(parents=True, exist_ok=True)
    out_stats.write_text(json.dumps(records, indent=2), encoding="utf-8")
    pd.DataFrame(records).to_csv(PROJECT_ROOT / "results/stats/retrieval_gate_probe.csv", index=False)
    print("\n=== Retrieval Gate Probe Summary ===", flush=True)
    print(pd.DataFrame(records).to_string(index=False), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
