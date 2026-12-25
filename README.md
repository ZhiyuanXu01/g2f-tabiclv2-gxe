# What Do Tabular Foundation Models Add to Multi-Environment Maize Yield Prediction?

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25602145.svg)](https://doi.org/10.5281/zenodo.25602145)

Reproducible codebase, statistical pipelines, figure/table generators, and LaTeX manuscript sources for:

> **What do tabular foundation models add to multi-environment maize yield prediction? Decomposition, context scaling, and complementarity**  
> Author: Zhiyuan Xu (Independent Researcher; `zhiyuan.xu01@outlook.com`)  
> Target Journal: *Computers and Electronics in Agriculture* (Elsevier)  
> Code Repository: [github.com/ZhiyuanXu01/g2f-tabiclv2-gxe](https://github.com/ZhiyuanXu01/g2f-tabiclv2-gxe)  
> Zenodo Archive DOI: [`10.5281/zenodo.25602145`](https://doi.org/10.5281/zenodo.25602145)

---

## 1. Data Provenance

All phenotype, genomic (SNP dosage), soil, weather, and APSIM environmental covariate (EC) inputs are public data from the **Genomes to Fields (G2F) 2024 Maize G×E Prediction Competition**, archived on CyVerse Data Commons:

- **Dataset DOI:** [`10.25739/78mn-4394`](https://doi.org/10.25739/78mn-4394)
- **Cohort sizes after standard plot-replicate aggregation:**
  - Historical training (2014–2023): `107,941` unique `(Env, Hybrid)` cells, `272` environments, `45` locations, `10` years, `5,027` hybrids (mean yield `9.6092 ± 2.9787 Mg/ha`).
  - Prospective 2024 test cohort: `9,486` unique `(Env, Hybrid)` cells, `22` environments, `22` locations, `1,063` hybrids (mean yield `10.8189 ± 2.9753 Mg/ha`).

---

## 2. Computational Environment

All GPU experiments and idle timing benchmarks were executed locally with zero cloud fallback on:

- **OS / CPU / RAM:** Windows 11, AMD Ryzen 5 5500, 32 GB RAM
- **GPU:** AMD Radeon RX 7800 XT (16 GB VRAM, native Windows ROCm/HIP 7.2.0)
- **Core packages:** Python 3.11.3, PyTorch `2.12.0a0+rocm7.13.0a20260313`, `tabicl 2.2.1`, `lightgbm 4.7.0`, `catboost 1.2.10`, `scikit-learn 1.9.1`, `scipy 1.17.1`, `numpy 2.4.6`, `pandas 3.1.2`, `matplotlib 3.11.2`

Exact pinned package versions and hardware metadata are recorded in [`requirements_rocm.txt`](requirements_rocm.txt) and [`environment_summary.json`](environment_summary.json).

---

## 3. Reproducible Pipeline Map (Script → Outputs → Paper Artifacts)

All scripts resolve the repository root automatically via `Path(__file__).resolve().parents[1]` (with optional `--project-root` CLI override where applicable; no hardcoded absolute drive paths).

| Stage | Script | Key Outputs (`results/`) | Paper Figures & Tables |
|---|---|---|---|
| 1. Download & clean G2F data | `src/download_g2f.py`, `src/prepare_data.py` | `data/processed/*.parquet`, `splits/*.parquet` | Table S1 |
| 2. Phenotypic variance decomposition | `src/export_yield_variance_components.py` | `results/stats/yield_variance_components.json` | Fig. 1a, Table S1 |
| 3. Classical baselines | `src/run_baselines.py` | `results/baselines/baseline_summary.csv` & OOF parquets | Fig. 2, Table 1, Table S2 |
| 4. Orthogonalized GBDT controls | `src/run_ortho_gbdt_controls.py` | `results/ortho_gbdt/ortho_gbdt_summary.csv` & parquets | Fig. 2, Table 1, Table S2 |
| 5. Multi-seed TabICLv2 scaling (seeds 42, 1042, 2042) | `src/run_multiseed_suite.py`, `src/aggregate_multiseed.py` | `results/multiseed/multiseed_scaling_summary.csv` | Fig. 2, Fig. 3, Table 1, Table 3 |
| 6. Controlled idle GPU timing & VRAM | `src/benchmark_controlled_timing.py` | `results/stats/controlled_gpu_timing.csv` | Fig. 4, Table 3 |
| 7. Same-architecture climate-retrieval probe | `src/probe_retrieval_gate.py` | `results/stats/retrieval_gate_probe.json` | Fig. S1, Table S4 |
| 8. Symmetric 13×9 fusion grid, M=3 control & Conformal UQ | `src/run_unified_fusion_grid.py` | `results/unified_fusion/*.csv`, `unified_fusion_weights.json` | Fig. 5, Fig. 6b, Fig. 7, Fig. S2–S4, Table 4, Table 5, Table S5 |
| 9. Cluster-robust hypothesis tests & sweet spot | `src/run_rigorous_stat_tests.py` | `results/stats/rigorous_stat_tests.csv`, `sweet_spot_evaluation.json` | Fig. 6a, Table S6 |
| 10. Stage-1 macro accuracy, breeding selection & post-hoc equivalence | `src/export_stage1_and_selection_metrics.py` | `results/stats/stage1_macro_env_accuracy.csv`, `selection_metrics_*.csv`, `posthoc_equivalence_sensitivity.json` | Table 2, Table 4 (Panel B), Table S2 |
| 11. Figures & Graphical Abstract | `src/generate_paper_figures.py` | `paper/figures/*.pdf`, `*.png`, `paper/graphical_abstract.*` | Figs. 1–7, S1–S4, Graphical Abstract |
| 12. LaTeX Tables | `src/generate_paper_tables.py` | `paper/tables/table*.tex` | Tables 1–5, S1–S6 |

---

## 4. Manuscript Deliverables (`paper/`)

- **`paper/main_review.pdf`** (`main_review.tex` + `manuscript_body.tex`): Double-spaced, line-numbered *Computers and Electronics in Agriculture* (`elsarticle [review]`) submission PDF.
- **`paper/main.pdf`** (`main.tex` + `manuscript_body.tex`): Compact single-spaced preprint (`elsarticle [preprint]`) suitable for bioRxiv / personal review.
- **`paper/supplement.pdf`** (`supplement.tex`): Standalone Supplementary Material (Tables S1–S6, Figs. S1–S4, Supplementary Note S1).
- **`paper/Highlights.docx` / `highlights.txt`**: Standalone Elsevier Highlights (5 bullets, each strictly ≤ 85 characters including spaces) for separate upload under the `Highlights` file category.
- **`paper/graphical_abstract.png` / `.pdf`**: 300-DPI Elsevier Graphical Abstract (190 × 98 mm).
- **`paper/cover_letter.pdf` / `.txt`**: Cover letter to the Editor-in-Chief of COMPAG with four suggested independent reviewers.

---

## 5. Archival & Citation

- **Code Archive (Zenodo):** Zhiyuan Xu. *g2f-tabiclv2-gxe: What do tabular foundation models add to multi-environment maize yield prediction? Decomposition, context scaling, and complementarity.* DOI: [`10.5281/zenodo.25602145`](https://doi.org/10.5281/zenodo.25602145).
- **Source Repository (GitHub):** [https://github.com/ZhiyuanXu01/g2f-tabiclv2-gxe](https://github.com/ZhiyuanXu01/g2f-tabiclv2-gxe).
- **Public Dataset (CyVerse):** Genomes to Fields (G2F) 2024 Maize G×E Prediction Competition archive. DOI: [`10.25739/78mn-4394`](https://doi.org/10.25739/78mn-4394).

Raw/processed G2F data files (linked directly via CyVerse DOI) and local caches/environments (`.venv_rocm/`, `.hf_cache/`, `.tabicl_rocm_offload/`, `.tmp/`, `results/**/*.parquet`) are intentionally excluded via `.gitignore`.
