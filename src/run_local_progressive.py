"""Progressive resumable local CPU runner (10K -> probe 50K -> 50K -> probe 108K -> 108K)."""

from __future__ import annotations

import gc
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
TMP_DIR = PROJECT_ROOT / ".tmp"
HF_CACHE = PROJECT_ROOT / ".hf_cache"
OFFLOAD_DIR = PROJECT_ROOT / ".tabicl_offload"
LOG_PATH = PROJECT_ROOT / "results/local_progressive.log"
PROBE_RELAXED_PATH = PROJECT_ROOT / "results/long_context/local_cpu_probe_relaxed.json"
PYTHON_EXE = PROJECT_ROOT / ".venv/Scripts/python.exe"
MODELS = ["tabicl_full_raw", "tabicl_twostage_ortho", "tabicl_multimodal_ortho"]


def _build_env() -> dict[str, str]:
    TMP_DIR.mkdir(parents=True, exist_ok=True)
    HF_CACHE.mkdir(parents=True, exist_ok=True)
    OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)
    env = os.environ.copy()
    env["TEMP"] = str(TMP_DIR)
    env["TMP"] = str(TMP_DIR)
    env["HF_HOME"] = str(HF_CACHE)
    env["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE / "hub")
    env["TABPFN_MODEL_CACHE_DIR"] = str(HF_CACHE / "tabpfn")
    env["PYTHONUNBUFFERED"] = "1"
    return env


def clean_offload_dir() -> None:
    if OFFLOAD_DIR.exists():
        for p in OFFLOAD_DIR.iterdir():
            try:
                if p.is_dir():
                    shutil.rmtree(p, ignore_errors=True)
                else:
                    p.unlink(missing_ok=True)
            except OSError:
                pass
    OFFLOAD_DIR.mkdir(parents=True, exist_ok=True)


def _log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _run_cmd(cmd: list[str], env: dict[str, str]) -> None:
    _log("EXEC: " + " ".join(cmd))
    with LOG_PATH.open("a", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=str(PROJECT_ROOT),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            sys.stdout.write(line)
            sys.stdout.flush()
            lf.write(line)
            lf.flush()
        rc = proc.wait()
    if rc != 0:
        raise RuntimeError(f"Command exited with code {rc}: {' '.join(cmd)}")


def run_tier(label: str, cfg_path: Path, max_ctx: int, env: dict[str, str]) -> None:
    _log(f"=== Starting tier {label} (max_ctx={max_ctx}, cfg={cfg_path.name}) ===")
    clean_offload_dir()
    base_cmd = [
        str(PYTHON_EXE),
        "-u",
        "-m",
        "src.run_long_context",
        "--project-root",
        str(PROJECT_ROOT),
        "--config",
        str(cfg_path),
    ]
    conf_cmd = [
        str(PYTHON_EXE),
        "-u",
        "-m",
        "src.conformal_long",
        "--project-root",
        str(PROJECT_ROOT),
        "--config",
        str(cfg_path),
    ]

    try:
        _run_cmd(
            base_cmd
            + ["--benchmarks", "prospective_2024", "--models", *MODELS, "--max-context-override", str(max_ctx)],
            env,
        )
        _run_cmd(
            base_cmd + ["--benchmarks", "lolo", "--models", *MODELS, "--max-context-override", str(max_ctx)],
            env,
        )
        _run_cmd(conf_cmd + ["--benchmarks", "lolo", "--models", *MODELS], env)
        _run_cmd(
            base_cmd + ["--benchmarks", "loyo", "--models", *MODELS, "--max-context-override", str(max_ctx)],
            env,
        )
        _run_cmd(
            conf_cmd + ["--benchmarks", "prospective_2024", "loyo", "lolo", "--models", *MODELS],
            env,
        )
    finally:
        clean_offload_dir()

    _log(f"=== Completed tier {label} ===")


def probe_cpu_tier(n_ctx: int) -> dict:
    _log(f"=== Running relaxed CPU probe for n_ctx={n_ctx} ===")
    clean_offload_dir()
    from src.features import FoldFeatureBuilder, G2FDataStore
    from src.probe_local_cpu import _probe_tabicl_cpu

    store = G2FDataStore.load(PROJECT_ROOT / "data/processed", PROJECT_ROOT / "data/processed/splits")
    tr = store.pheno_train.reset_index(drop=True)
    te = store.prosp_2024_tags.reset_index(drop=True)
    builder = FoldFeatureBuilder(n_g_pcs=64, n_ec_pcs=32, gxe_g_pcs=16, gxe_e_pcs=16, seed=42).fit(tr, store)
    X_tr, _ = builder.transform_tabular(tr, store)
    X_te, _ = builder.transform_tabular(te, store)
    y_tr = tr["Yield_Mg_ha"].to_numpy(dtype="float32")

    res = _probe_tabicl_cpu(X_tr, y_tr, X_te, n_ctx=n_ctx, seed=42)
    PROBE_RELAXED_PATH.parent.mkdir(parents=True, exist_ok=True)
    existing: list[dict] = []
    if PROBE_RELAXED_PATH.exists():
        existing = [r for r in json.loads(PROBE_RELAXED_PATH.read_text(encoding="utf-8")) if int(r["n_ctx"]) != int(res["n_ctx"])]
    existing.append(res)
    existing.sort(key=lambda r: int(r["n_ctx"]))
    PROBE_RELAXED_PATH.write_text(json.dumps(existing, indent=2), encoding="utf-8")
    _log(f"Relaxed probe result (n_ctx={n_ctx}): {json.dumps(res)}")

    del store, tr, te, builder, X_tr, X_te, y_tr
    gc.collect()
    clean_offload_dir()
    return res


def main() -> int:
    env = _build_env()
    for k, v in env.items():
        if k in ("TEMP", "TMP", "HF_HOME", "HUGGINGFACE_HUB_CACHE", "TABPFN_MODEL_CACHE_DIR"):
            os.environ[k] = v

    # Stage 1: Complete 10K suite
    run_tier("10k", PROJECT_ROOT / "configs/long_context_local_10k.yaml", 10000, env)

    # Stage 2: Relaxed 50K probe (no artificial timeout cutoff)
    p50 = probe_cpu_tier(50000)
    if p50.get("status") != "ok" or not bool(p50.get("finite", False)):
        _log("STOPPING BEFORE 50K TIER: relaxed 50K CPU probe failed or non-finite.")
        return 0

    # Stage 3: Full 50K suite
    run_tier("50k", PROJECT_ROOT / "configs/long_context_local_50k.yaml", 50000, env)

    # Stage 4: Relaxed 108K probe (no artificial timeout cutoff)
    p108 = probe_cpu_tier(107941)
    if p108.get("status") != "ok" or not bool(p108.get("finite", False)):
        _log("STOPPING BEFORE 108K TIER: relaxed 108K CPU probe failed or non-finite.")
        return 0

    # Stage 5: Full 108K suite
    run_tier("108k", PROJECT_ROOT / "configs/long_context_local_108k.yaml", -1, env)
    _log("=== ALL LOCAL PROGRESSIVE TIERS COMPLETED ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
