"""Resumable multi-seed ROCm runner for nested context scaling (seeds 1042, 2042) on RX 7800 XT."""

from __future__ import annotations

import argparse
import json
import shutil
import subprocess
import sys
import time
from pathlib import Path

from src.run_local_rocm_suite import PROJECT_ROOT, PYTHON_EXE, _build_env, clean_offload_dir

CFG_ROCM = PROJECT_ROOT / "configs/long_context_rocm_108k.yaml"
FOLD_CACHE_DIR = PROJECT_ROOT / ".fold_cache"
MULTISEED_ROOT = PROJECT_ROOT / "results/multiseed"
LOG_PATH = MULTISEED_ROOT / "multiseed_rocm_suite.log"

TIER_TO_CTX: dict[str, int] = {
    "1k": 1000,
    "3k": 3000,
    "10k": 10000,
    "25k": 25000,
    "50k": 50000,
    "full": -1,
}
DEFAULT_TIERS = ["1k", "3k", "10k", "25k", "full", "50k"]
DEFAULT_BENCHMARKS = ["prospective_2024", "lolo", "loyo"]
EXPECTED_ROWS = {"prospective_2024": 9486, "lolo": 107941, "loyo": 107941}
MIN_C_FREE_BYTES = int(3.5 * (1024**3))


def _log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(line + "\n")


def _check_c_drive_free() -> None:
    free_b = shutil.disk_usage("C:\\").free
    free_gb = free_b / (1024**3)
    if free_b < MIN_C_FREE_BYTES:
        raise RuntimeError(
            f"C: drive free space dropped to {free_gb:.2f} GB (< 3.50 GB safety threshold). Aborting."
        )


def _is_run_complete_gpu(out_dir: Path, benchmark: str, model: str) -> bool:
    pq = out_dir / benchmark / f"{model}_oof_preds.parquet"
    sj = out_dir / benchmark / f"{model}_summary.json"
    if not (pq.exists() and sj.exists()):
        return False
    try:
        info = json.loads(sj.read_text(encoding="utf-8"))
        folds = info.get("fold_details", [])
        if not folds:
            return False
        if any(str(fd.get("device", "")) != "cuda" for fd in folds):
            return False
        return True
    except Exception:
        return False


def _run_one(
    seed: int,
    tier: str,
    benchmark: str,
    model: str,
    env: dict[str, str],
) -> None:
    out_dir = MULTISEED_ROOT / f"seed_{seed}" / f"tier_{tier}"
    if _is_run_complete_gpu(out_dir, benchmark, model):
        _log(f"SKIP complete GPU run: seed={seed} tier={tier} benchmark={benchmark} model={model}")
        return

    _check_c_drive_free()
    clean_offload_dir()
    ctx = TIER_TO_CTX[tier]
    cmd = [
        str(PYTHON_EXE),
        "-u",
        "-m",
        "src.run_long_context",
        "--config",
        str(CFG_ROCM),
        "--benchmarks",
        benchmark,
        "--models",
        model,
        "--max-context-override",
        str(ctx),
        "--seed-override",
        str(seed),
        "--sampling-mode",
        "nested_stratified",
        "--fold-cache-dir",
        str(FOLD_CACHE_DIR),
        "--results-dir-override",
        str(out_dir),
    ]
    _log(f"EXEC: {' '.join(cmd)}")
    try:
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
            raise RuntimeError(f"Subprocess failed with rc={rc}: seed={seed} tier={tier} {benchmark}/{model}")
        if not _is_run_complete_gpu(out_dir, benchmark, model):
            raise RuntimeError(
                f"Run completed but failed GPU/artifact check: seed={seed} tier={tier} {benchmark}/{model}"
            )
    finally:
        clean_offload_dir()


def _plan_jobs_for_seed_benchmark(tiers: list[str], benchmark: str) -> list[tuple[str, str]]:
    """Cache-first ordering: populate Stage 1 + Stage 2A caches at 1k first, then run remaining tiers."""
    tier_order = [t for t in DEFAULT_TIERS if t in tiers] + [t for t in tiers if t not in DEFAULT_TIERS]
    jobs: list[tuple[str, str]] = []
    if benchmark == "prospective_2024":
        if "1k" in tier_order:
            jobs.append(("1k", "tabicl_multimodal_ortho"))
        for t in tier_order:
            if t != "1k":
                jobs.append((t, "tabicl_multimodal_ortho"))
        for t in tier_order:
            jobs.append((t, "tabicl_twostage_ortho"))
        for t in tier_order:
            jobs.append((t, "tabicl_full_raw"))
    else:
        if "1k" in tier_order:
            jobs.append(("1k", "tabicl_multimodal_ortho"))
        for t in tier_order:
            jobs.append((t, "tabicl_twostage_ortho"))
            if not (t == "1k"):
                jobs.append((t, "tabicl_multimodal_ortho"))
    return jobs


def main() -> int:
    parser = argparse.ArgumentParser(description="Run nested multi-seed ROCm scaling suite.")
    parser.add_argument("--seeds", nargs="+", type=int, default=[1042, 2042])
    parser.add_argument(
        "--tiers",
        nargs="+",
        default=DEFAULT_TIERS,
        choices=list(TIER_TO_CTX.keys()),
    )
    parser.add_argument(
        "--benchmarks",
        nargs="+",
        default=DEFAULT_BENCHMARKS,
        choices=DEFAULT_BENCHMARKS,
    )
    args = parser.parse_args()

    FOLD_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    MULTISEED_ROOT.mkdir(parents=True, exist_ok=True)
    env = _build_env()

    t0 = time.perf_counter()
    for seed in args.seeds:
        for benchmark in args.benchmarks:
            jobs = _plan_jobs_for_seed_benchmark(args.tiers, benchmark)
            _log(f"=== Seed {seed} | Benchmark {benchmark} ({len(jobs)} runs) ===")
            for tier, model in jobs:
                _run_one(seed=int(seed), tier=tier, benchmark=benchmark, model=model, env=env)

    elapsed = round(time.perf_counter() - t0, 1)
    _log(f"=== ALL REQUESTED MULTISEED RUNS COMPLETE in {elapsed}s ===")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
