"""Local AMD RX 7800 XT Native Windows ROCm suite runner (108k_2024, 10k, 108k_cv, all)."""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[1]
PYTHON_EXE = PROJECT_ROOT / ".venv_rocm/Scripts/python.exe"
TMP_DIR = PROJECT_ROOT / ".tmp"
HF_CACHE = PROJECT_ROOT / ".hf_cache"
CACHE_DIR = PROJECT_ROOT / ".cache"
CONFIG_DIR = PROJECT_ROOT / ".config"
MIOPEN_DIR = PROJECT_ROOT / ".miopen_cache"
OFFLOAD_DIR = PROJECT_ROOT / ".tabicl_rocm_offload"
LOG_PATH = PROJECT_ROOT / "results/local_rocm_suite.log"

MODELS = ["tabicl_full_raw", "tabicl_twostage_ortho", "tabicl_multimodal_ortho"]
CFG_1K = PROJECT_ROOT / "configs/long_context_rocm_1k.yaml"
CFG_3K = PROJECT_ROOT / "configs/long_context_rocm_3k.yaml"
CFG_10K = PROJECT_ROOT / "configs/long_context_rocm_10k.yaml"
CFG_25K = PROJECT_ROOT / "configs/long_context_rocm_25k.yaml"
CFG_50K = PROJECT_ROOT / "configs/long_context_rocm_50k.yaml"
CFG_108K = PROJECT_ROOT / "configs/long_context_rocm_108k.yaml"


def _build_env() -> dict[str, str]:
    for d in (
        TMP_DIR,
        HF_CACHE,
        HF_CACHE / "hub",
        HF_CACHE / "tabpfn",
        CACHE_DIR,
        CONFIG_DIR,
        MIOPEN_DIR / "userdb",
        MIOPEN_DIR / "kernels",
        OFFLOAD_DIR,
    ):
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TEMP"] = str(TMP_DIR)
    env["TMP"] = str(TMP_DIR)
    env["HF_HOME"] = str(HF_CACHE)
    env["HUGGINGFACE_HUB_CACHE"] = str(HF_CACHE / "hub")
    env["TABPFN_MODEL_CACHE_DIR"] = str(HF_CACHE / "tabpfn")
    env["XDG_CACHE_HOME"] = str(CACHE_DIR)
    env["XDG_CONFIG_HOME"] = str(CONFIG_DIR)
    env["MIOPEN_USER_DB_PATH"] = str(MIOPEN_DIR / "userdb")
    env["MIOPEN_CUSTOM_CACHE_DIR"] = str(MIOPEN_DIR / "kernels")
    env["MIOPEN_LOG_LEVEL"] = "1"
    env["TORCH_ROCM_AOTRITON_ENABLE_EXPERIMENTAL"] = "1"
    # Blank out PYTORCH_CUDA_ALLOC_CONF so os.environ.setdefault("expandable_segments:True") does not warn on Windows HIP
    env["PYTORCH_CUDA_ALLOC_CONF"] = ""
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


def _run_clean(cmd: list[str], env: dict[str, str]) -> None:
    clean_offload_dir()
    try:
        _run_cmd(cmd, env)
    finally:
        clean_offload_dir()


def _base_cmd(module_name: str, cfg_path: Path) -> list[str]:
    return [
        str(PYTHON_EXE),
        "-u",
        "-m",
        module_name,
        "--project-root",
        str(PROJECT_ROOT),
        "--config",
        str(cfg_path),
    ]


def run_stage_108k_2024(env: dict[str, str]) -> None:
    _log("=== STAGE 108k_2024 START ===")
    _run_clean(
        _base_cmd("src.run_long_context", CFG_108K)
        + ["--benchmarks", "prospective_2024", "--models", *MODELS, "--max-context-override", "-1"],
        env,
    )
    _run_clean(
        _base_cmd("src.export_long_diagnostics", CFG_108K)
        + ["--benchmarks", "prospective_2024", "--models", *MODELS],
        env,
    )
    _log("=== STAGE 108k_2024 DONE ===")


def run_stage_tier(label: str, cfg_path: Path, max_ctx: int, env: dict[str, str]) -> None:
    """Run all 3 benchmarks, Conformal UQ, and diagnostics for a context-size tier."""
    _log(f"=== STAGE {label} (max_ctx={max_ctx}) START ===")
    ctx_arg = str(int(max_ctx))
    _run_clean(
        _base_cmd("src.run_long_context", cfg_path)
        + ["--benchmarks", "prospective_2024", "--models", *MODELS, "--max-context-override", ctx_arg],
        env,
    )
    _run_clean(
        _base_cmd("src.run_long_context", cfg_path)
        + ["--benchmarks", "lolo", "--models", *MODELS, "--max-context-override", ctx_arg],
        env,
    )
    _run_clean(
        _base_cmd("src.conformal_long", cfg_path) + ["--benchmarks", "lolo", "--models", *MODELS],
        env,
    )
    _run_clean(
        _base_cmd("src.run_long_context", cfg_path)
        + ["--benchmarks", "loyo", "--models", *MODELS, "--max-context-override", ctx_arg],
        env,
    )
    _run_clean(
        _base_cmd("src.conformal_long", cfg_path)
        + ["--benchmarks", "prospective_2024", "loyo", "lolo", "--models", *MODELS],
        env,
    )
    _run_clean(
        _base_cmd("src.export_long_diagnostics", cfg_path)
        + ["--benchmarks", "prospective_2024", "loyo", "lolo", "--models", *MODELS],
        env,
    )
    _log(f"=== STAGE {label} DONE ===")


def run_stage_10k(env: dict[str, str]) -> None:
    run_stage_tier("10k", CFG_10K, 10000, env)


def run_stage_10k_2024_gpu_refresh(env: dict[str, str]) -> None:
    """Back up CPU 10K 2024 multimodal checkpoint and re-run it on RX 7800 XT GPU."""
    _log("=== STAGE 10k_2024_gpu_refresh START ===")
    r10_24 = PROJECT_ROOT / "results/long_context_10k/prospective_2024"
    backup_dir = PROJECT_ROOT / "results/long_context_10k/cpu_2024_backup"
    backup_dir.mkdir(parents=True, exist_ok=True)
    for src_p in r10_24.glob("tabicl_multimodal_ortho*"):
        dst_p = backup_dir / src_p.name
        if src_p.is_dir():
            if dst_p.exists():
                shutil.rmtree(dst_p, ignore_errors=True)
            shutil.copytree(src_p, dst_p)
        else:
            shutil.copy2(src_p, dst_p)

    folds_dir = r10_24 / "tabicl_multimodal_ortho_folds"
    for f_p in folds_dir.glob("fold_2024.*"):
        f_p.unlink(missing_ok=True)

    _run_clean(
        _base_cmd("src.run_long_context", CFG_10K)
        + ["--benchmarks", "prospective_2024", "--models", "tabicl_multimodal_ortho", "--max-context-override", "10000"],
        env,
    )
    _run_clean(
        _base_cmd("src.conformal_long", CFG_10K)
        + ["--benchmarks", "prospective_2024", "loyo", "lolo", "--models", *MODELS],
        env,
    )
    _run_clean(
        _base_cmd("src.export_long_diagnostics", CFG_10K)
        + ["--benchmarks", "prospective_2024", "loyo", "lolo", "--models", *MODELS],
        env,
    )
    _log("=== STAGE 10k_2024_gpu_refresh DONE ===")


def run_stage_108k_cv(env: dict[str, str]) -> None:
    _log("=== STAGE 108k_cv START ===")
    _run_clean(
        _base_cmd("src.run_long_context", CFG_108K)
        + ["--benchmarks", "lolo", "--models", *MODELS, "--max-context-override", "-1"],
        env,
    )
    _run_clean(
        _base_cmd("src.conformal_long", CFG_108K) + ["--benchmarks", "lolo", "--models", *MODELS],
        env,
    )
    _run_clean(
        _base_cmd("src.run_long_context", CFG_108K)
        + ["--benchmarks", "loyo", "--models", *MODELS, "--max-context-override", "-1"],
        env,
    )
    _run_clean(
        _base_cmd("src.conformal_long", CFG_108K)
        + ["--benchmarks", "prospective_2024", "loyo", "lolo", "--models", *MODELS],
        env,
    )
    _run_clean(
        _base_cmd("src.export_long_diagnostics", CFG_108K)
        + ["--benchmarks", "prospective_2024", "loyo", "lolo", "--models", *MODELS],
        env,
    )
    _log("=== STAGE 108k_cv DONE ===")


def main() -> int:
    parser = argparse.ArgumentParser(description="Run Long-Context TabICLv2 suite locally on RX 7800 XT ROCm.")
    parser.add_argument(
        "--stage",
        required=True,
        choices=[
            "108k_2024",
            "1k",
            "3k",
            "1k_3k",
            "10k",
            "10k_2024_gpu_refresh",
            "25k",
            "50k",
            "25k_50k",
            "108k_cv",
            "all",
        ],
    )
    args = parser.parse_args()

    if not PYTHON_EXE.exists():
        raise FileNotFoundError(f"ROCm Python executable not found: {PYTHON_EXE}")

    env = _build_env()
    if args.stage == "108k_2024":
        run_stage_108k_2024(env)
    elif args.stage == "1k":
        run_stage_tier("1k", CFG_1K, 1000, env)
    elif args.stage == "3k":
        run_stage_tier("3k", CFG_3K, 3000, env)
    elif args.stage == "1k_3k":
        run_stage_tier("1k", CFG_1K, 1000, env)
        run_stage_tier("3k", CFG_3K, 3000, env)
    elif args.stage == "10k":
        run_stage_10k(env)
    elif args.stage == "10k_2024_gpu_refresh":
        run_stage_10k_2024_gpu_refresh(env)
    elif args.stage == "25k":
        run_stage_tier("25k", CFG_25K, 25000, env)
    elif args.stage == "50k":
        run_stage_tier("50k", CFG_50K, 50000, env)
    elif args.stage == "25k_50k":
        run_stage_tier("25k", CFG_25K, 25000, env)
        run_stage_tier("50k", CFG_50K, 50000, env)
    elif args.stage == "108k_cv":
        run_stage_108k_cv(env)
    elif args.stage == "all":
        run_stage_108k_2024(env)
        run_stage_tier("1k", CFG_1K, 1000, env)
        run_stage_tier("3k", CFG_3K, 3000, env)
        run_stage_10k(env)
        run_stage_tier("25k", CFG_25K, 25000, env)
        run_stage_tier("50k", CFG_50K, 50000, env)
        run_stage_108k_cv(env)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
