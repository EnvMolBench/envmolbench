# ES&T paper core code

Core code for:

> Li, H.; Wu, Z.; Zhong, S. *Activity Landscape Roughness Anticipates Machine-Learning
> Reliability Across Environmental Chemistry Endpoints.* **Environ. Sci. Technol.** 2026.
> [doi:10.1021/acs.est.6c06820](https://pubs.acs.org/doi/10.1021/acs.est.6c06820)

This package contains only the code needed to reproduce the paper's model training,
non-graphical benchmark analyses, and the reviewer-requested revision analyses. Plotting,
Microsoft Word generation, response-letter generation, formatting, package-audit
helpers, raw data, trained weights, prediction files, and generated results are not
included. File integrity can be checked with `sha256sum -c MANIFEST.sha256`.

## Directory layout

```text
est_paper_code/
├── model_training/
│   ├── non_pretrained/                  # models trained from scratch
│   │   ├── ml_pipeline/                 # shared pipeline: cleaning, features, deterministic
│   │   │                                # splitting, TPE search, evaluation, result export
│   │   ├── gnn_suite/                   # GCN / MPNN data, models, objective, training
│   │   ├── train_classical_ml.ipynb     # entry: RF / XGBoost / CatBoost / SVM / ... (ml_pipeline)
│   │   ├── train_gnn.ipynb              # entry: GCN / MPNN (ml_pipeline + gnn_suite)
│   │   └── train_cnn_resnet18.ipynb     # entry: ResNet18 on molecular images
│   └── pretrained/                      # fine-tuning of pretrained models
│       ├── train_chemberta.ipynb        # ChemBERTa-2
│       ├── train_chemprop.ipynb         # Chemprop / CheMeleon
│       └── train_unimol.ipynb           # Uni-Mol
├── benchmark_analysis/                  # non-graphical benchmark analyses (one folder each)
│   ├── scaffold_acyclic_stats/          # acyclic-molecule / Bemis-Murcko scaffold statistics
│   ├── dataset_overlap/                 # molecule overlap between the 45 endpoints
│   ├── pharma_chemical_space_overlap/   # overlap with MoleculeNet / TDC chemical space
│   ├── landscape_roughness_metrics/     # NNDR (classification) and SALI (regression)
│   ├── split_consistency/               # random vs scaffold split comparison
│   ├── balanced_accuracy_sensitivity/   # balanced-accuracy sensitivity
│   ├── conformal_from_predictions/      # conformal prediction from saved predictions
│   ├── pharma_to_env_extrapolation/     # pharmaceutical (TDC) -> environmental extrapolation, RF
│   └── pharma_to_env_extrapolation_chemprop/   # same, with Chemprop
├── revision_analysis/                   # corrected / reviewer-requested analyses (scripts)
├── config/
│   └── cliff_ablation_model_settings.csv   # fixed XGBoost settings for the cliff ablation
├── requirements.txt
├── MANIFEST.sha256
└── README.md
```

- `model_training/non_pretrained/ml_pipeline/` implements feature construction,
  deterministic splitting, TPE search, evaluation, and result export; it is imported by
  the three `train_*.ipynb` entry notebooks in the same folder and (for
  `data_splitter.DataSplitter`) by the pretrained-model notebooks.
- `benchmark_analysis/` notebooks have had outputs cleared and plotting cells removed.
  Each notebook lives in its own folder and reads inputs relative to the package root
  (`../../data_raw/...`).
- `revision_analysis/` contains the corrected training-partition roughness analyses,
  sensitivity analyses, split audit, method rankings, foundation-model aggregation,
  redesigned cliff ablation, and the 13-test Benjamini-Hochberg correction.

### `revision_analysis/` scripts

| Script | Role |
|---|---|
| `roughness_core.py` | Standalone library: deterministic 80/10/10 Bemis-Murcko split, ECFP4 NNDR/SALI definitions, all training-partition roughness statistics |
| `endpoint_aliases.py` | Historical endpoint-name aliases used by the other scripts |
| `run_training_roughness.py` | Step 1 — training-partition roughness with the notebook's exact NNDR subsampling |
| `run_fingerprint_sensitivity.py` | Step 2 — fingerprint sensitivity on scaffold-training partitions |
| `run_additional_sensitivity.py` | Step 3 — additional training-partition sensitivity analyses (revised SI) |
| `run_split_audit.py` | Step 4 — realized scaffold split sizes and class composition |
| `finalize_split_audit.py` | Step 5 — adds validation/test class-purity counts to the audit |
| `run_threshold_sensitivity.py` | Step 6 — method-family sensitivity over training-roughness percentiles |
| `summarize_regressions.py` | Step 7 — standardized OLS tables for the revised SI |
| `run_method_rankings.py` | Step 8 — roughness-stratified method rankings |
| `run_foundation_summary.py` | Step 9 — foundation-model comparison with corrected metric fields |
| `run_foundation_summary_balanced.py` | Step 10 — same, top-five classification + top-five regression |
| `cliff_ablation_core.py` | Library: leakage-controlled cliff ablation aligned with the benchmark split |
| `run_cliff_ablation.py` | Step 11 — final cliff-ablation entry point (identical fingerprints excluded for SALI) |
| `run_fdr_correction.py` | Step 12 — Benjamini-Hochberg correction of the 13 prespecified tests |

## Installation

```bash
pip install -r requirements.txt
```

## Required inputs (not included)

Place the manuscript data/results under the package root using the original layout:

1. Endpoint CSVs: `data_raw/datasets/<endpoint>.csv`, with `smiles` and `label`.
2. Aggregated benchmark results: `data_raw/data/combined_benchmarks.json`.
3. Existing best-performance tables used only to attach held-out outcomes:
   `analysis/sali_nndr/cls_nndr_results.csv` and
   `analysis/sali_nndr/reg_sali_results.csv`.
4. Ensemble calibration input:
   `analysis/conformal_from_predictions/conformal_calibration_results_classification.csv`.
5. Other analysis-specific prediction files referenced by notebooks.

All revision scripts use paths relative to this package root and write to
`revision_outputs/`.

## Recommended revision-analysis order

Run commands from `revision_analysis/`:

```text
python run_training_roughness.py
python run_fingerprint_sensitivity.py
python run_additional_sensitivity.py
python run_split_audit.py
python finalize_split_audit.py
python run_threshold_sensitivity.py
python summarize_regressions.py
python run_method_rankings.py
python run_foundation_summary.py
python run_foundation_summary_balanced.py
python run_cliff_ablation.py
python run_fdr_correction.py
```

The redesigned cliff ablation retrains XGBoost for five classification and five
regression endpoints. It deliberately performs no new endpoint-specific TPE search:
baseline and Condition B share one prespecified configuration and use the unchanged
10% validation partition for 50-round early stopping. This paired design isolates
the effect of removing training cliffs from condition-specific retuning; its scores
are not presented as endpoint-wise optimized absolute performance. Main benchmark
classical models and GCN/MPNN retain the documented maximum 300-trial TPE protocol.

## Reproducibility notes

- Deterministic seed for corrected analyses: 42.
- Primary representation: ECFP4/Morgan radius 2, 2,048 bits.
- Main split: one deterministic Bemis-Murcko 80/10/10 train/validation/test split.
- Regression labels and roughness normalization use training values only.
- `run_cliff_ablation.py` is the final ablation entry point; it
  excludes identical fingerprints from regression SALI nearest-neighbor searches.
