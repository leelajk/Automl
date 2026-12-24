# Do LLM Supervisors Follow the User's Goal?

Code, protocol and per-run results for an evaluation of goal-conditioned decisions in an LLM-supervised AutoML pipeline (10 tabular datasets, 19 goal wordings, 5 repeats).

## Folders

| Folder | Contents |
|---|---|
| `backend/` | Flask app, pipeline (`graph/`), experiment and analysis scripts |
| `protocol/` | Frozen criteria (`criteria.txt`), goal wordings, rater sheets |
| `results/` | `res_v2_quick_<dataset>.csv`: first model, rules, random (210 runs each). `res_v2_alt_combined.csv`: second model (950 runs) |

## Setup

Python 3.11.

```bash
pip install -r requirements.txt
```

For new LLM runs, create `backend/.env` containing `NVIDIA_API_KEY=your-key`. Never commit it.

## Regenerate the analysis (no API key needed)

From the repository root:

```bash
python -c "import pandas as pd,glob; pd.concat(map(pd.read_csv,sorted(glob.glob('results/res_v2_quick_*.csv')))).to_csv('results/all_first_model.csv',index=False)"
cd backend
python analyze_control_experiment.py --csv ../results/all_first_model.csv --wording-labels ../protocol/wording_labels_rater1.csv ../protocol/wording_labels_rater2.csv --sensitivity-exclude-goals accuracy
```

| Paper item | Output section |
|---|---|
| Tables 4, 5, 8 | 7b (frozen acceptance criteria) |
| Table 6 | 7c (paraphrase decision consistency) |
| Gower distances | 8 (pipeline distance) |
| Report-LLM fallbacks | 4b |

Not covered by the command above: the second-model comparison (Table 7) and the decomposition without the ranking-metric field.

## Rerun the experiment

Download the datasets into `data/` using the file names below, then from `backend/`:

```bash
python control_experiment.py --dataset-dir ../data --repeats 5 --decision-modes llm,deterministic --include-paraphrase --include-keyword-conflict --include-constraint-conflict --include-adversarial --target-column-map "abalone.csv=Rings,airfoil_self_noise.csv=sound_pressure_level,auto_mpg.csv=mpg,diabetes.csv=target,insurance.csv=charges,california_housing.csv=median_house_value,bank_marketing.csv=deposit,breast_cancer_wdbc.csv=diagnosis,creditcard_fraud.csv=Class,german_credit.csv=Risk" --out rerun.csv
```

The random supervisor was run on the four base conditions only: use `--decision-modes random` without the `--include-*` flags.

Models: `nvidia/nemotron-3.5-lightning-30b-a3b` (default) and `minimaxai/minimax-m3.1-flash` (set `AUTOML_SUPERVISOR_MODEL` and `AUTOML_TRAINING_MODEL`). Hosted models can be retired or change, and LLM outputs vary, so new runs will not match exactly.

## Datasets

| File | Source |
|---|---|
| abalone.csv | https://www.kaggle.com/datasets/rodolfomendes/abalone-dataset |
| airfoil_self_noise.csv | https://doi.org/10.24432/C5VW2C |
| auto_mpg.csv | seaborn `mpg` without the `name` column (https://github.com/mwaskom/seaborn-data) |
| diabetes.csv | scikit-learn `load_diabetes(scaled=False)` |
| insurance.csv | https://www.kaggle.com/datasets/mirichoi0218/insurance |
| california_housing.csv | https://www.kaggle.com/datasets/camnugent/california-housing-prices |
| bank_marketing.csv | https://www.kaggle.com/datasets/janiobachmann/bank-marketing-dataset |
| breast_cancer_wdbc.csv | https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data |
| creditcard_fraud.csv | https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud (50,000-row subsample) |
| german_credit.csv | https://www.kaggle.com/datasets/kabure/german-credit-data-with-risk |

## Notes on reproducibility

- **Commit IDs:** The commit IDs in the result files refer to a private development repository. The code published here may differ from the version used for those runs.
- **Output folder:** `backend/run_all.py` has a hardcoded Windows path in `RESULT_DIR` (line 75). Before running this script, change it to a folder on your own machine. The analysis and rerun commands above do not call `run_all.py` directly.
  
## Authors

Dharshan Yadav D. K., Leela G. M., Mukilan U., Sudheesh V. Faculty guide: Ms. P. Gomathi. PSG Institute of Technology and Applied Research.

## Archive and citation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25603536.svg)](https://doi.org/10.5281/zenodo.25603536)

Archived code and files: https://doi.org/10.5281/zenodo.25603536

If you use this work, please cite:

> Dharshan Yadav D. K., Leela G. M., Mukilan U., Sudheesh V. (2026). *Goal Alignment in LLM-Supervised AutoML: code and data*. Zenodo. https://doi.org/10.5281/zenodo.25603536

## License

MIT. See [LICENSE](LICENSE).
