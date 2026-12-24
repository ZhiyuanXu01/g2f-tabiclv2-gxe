"""Package lightweight code, configs, and processed G2F data into colab_bundle.zip."""

from __future__ import annotations

import argparse
import zipfile
from pathlib import Path


def build_colab_bundle(project_root: Path, out_zip: Path) -> tuple[int, float]:
    include_files: list[Path] = []

    # 1. Configs & pyproject
    for p in [
        project_root / "configs/long_context_config.yaml",
        project_root / "configs/baseline_config.yaml",
        project_root / "pyproject.toml",
    ]:
        if p.exists():
            include_files.append(p)

    # 2. All Python source files under src/
    for p in sorted((project_root / "src").rglob("*.py")):
        if "__pycache__" not in p.parts:
            include_files.append(p)

    # 3. All processed datasets & splits (~10.74 MB)
    for p in sorted((project_root / "data/processed").rglob("*")):
        if p.is_file():
            include_files.append(p)

    # 4. Baseline summaries & OOF parquets for head-to-head comparison on Colab
    baselines_dir = project_root / "results/baselines"
    if baselines_dir.exists():
        for p in sorted(baselines_dir.rglob("*")):
            if p.is_file() and p.suffix in (".csv", ".json", ".parquet"):
                include_files.append(p)

    # 5. Conformal baseline summary for quantile_lgbm reference comparison
    conf_sum = project_root / "results/conformal/conformal_summary.csv"
    if conf_sum.exists():
        include_files.append(conf_sum)

    out_zip.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for p in include_files:
            arcname = str(p.relative_to(project_root)).replace("\\", "/")
            zf.write(p, arcname=arcname)

    size_mb = out_zip.stat().st_size / (1024 * 1024)
    print(f"Created {out_zip} ({len(include_files)} files, {size_mb:.2f} MB)")
    return len(include_files), size_mb


def main() -> int:
    parser = argparse.ArgumentParser(description="Create colab_bundle.zip for Google Colab Pro.")
    parser.add_argument("--project-root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    root = args.project_root.resolve()
    out_zip = args.out if args.out else (root / "colab_bundle.zip")
    build_colab_bundle(root, out_zip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
