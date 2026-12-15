# Results

**Start here:** [`summary_table.csv`](summary_table.csv) and [`headline_accuracy.png`](headline_accuracy.png) hold the final numbers. They are rebuilt from the raw predictions with `python -m src.make_results_table`.

## Final results

| File | What it is |
|---|---|
| `summary_table.csv` | One row per model: accuracy with 95% CI, macro F1, balanced accuracy, unparsed count, latency |
| `significance_vs_xgboost.csv` | Paired McNemar test of each model against XGBoost |
| `headline_accuracy.png` | Accuracy with 95% confidence intervals (the README chart) |
| `baseline_predictions.csv` | Per-row RF and XGBoost predictions and probabilities on the test set |

## Raw LLM predictions (one row per test example)

| File | Run |
|---|---|
| `week3_zeroshot_raw.csv` | Nano 4B zero-shot |
| `week3_fewshot_raw.csv` | Nano 4B few-shot |
| `week4_zeroshot_raw.csv` | Nano 30B zero-shot, reasoning on |
| `week4_fewshot_raw.csv` | Nano 30B few-shot, reasoning on |
| `week4_nothink_raw.csv` | Nano 30B zero-shot, reasoning off |
| `week2_manual_tests.csv` | Hand-checked prompt tests from prompt development |

Columns include the true label, the predicted label, the model's reasoning trace, latency (ms) and output tokens.

## Figures by notebook

- **01 Baselines:** `label_distribution.png`, `occupation_by_class.png`, `occupation_frequency_histogram.png`, `rf_feature_importances.png`, `xgb_feature_importances.png`, `cm_random_forest_(100_trees).png`, `cm_xgboost.png`, `week1_baseline_comparison.png`
- **03 Nano 4B:** `verdict_balance_check.png`, `cm_nano_4b_zero-shot.png`, `cm_nano_4b_few-shot.png`, `week3_accuracy_by_difficulty.png`, `week3_cluster_accuracy.png`, `week3_cluster_analysis.csv`
- **04 Nano 30B:** `cm_nano_30b_zero-shot.png`, `cm_nano_30b_few-shot.png`, `cm_nano_30b_reasoning_off.png`, `week4_accuracy_by_difficulty.png`, `week4_cluster_accuracy.png`, `week4_cluster_analysis.csv`, `week4_full_comparison.png`
- **05 Error analysis:** `week5_final_comparison.png`, `week5_agreement.png`, `week5_accuracy_by_occupation.png`, `week5_accuracy_by_age.png`, `week5_feature_importances.png`, `week5_llm_feature_attribution.png`, `week5_llm_vs_xgb.png`, `week5_manager_removal.png`, `week5_manager_removal.csv`

## Fine-tuning (created when notebook 06 is run)

| File | What it is |
|---|---|
| `finetune_raw.csv` | Per-row predictions of the LoRA fine-tuned Nano 4B on the 615 test rows |
| `finetune_loss.png` | Training and validation loss curves |

Once `finetune_raw.csv` exists, `python -m src.make_results_table` adds the fine-tuned model to `summary_table.csv` and the headline chart automatically.

## Older summary tables

`metrics.csv` and `week5_final_summary.csv` are the running tables the notebooks wrote during the project. They score LLM runs only on the answers that parsed, so for the few-shot runs they show slightly higher accuracy (e.g. Nano 30B few-shot 68.2% on 563 rows) than `summary_table.csv`, which counts unparsed answers as wrong (62.4% on 615 rows). Their `auc_roc` column also mixes two definitions: probabilistic AUC for RF/XGBoost in `metrics.csv`, and hard-label AUC (equal to balanced accuracy) everywhere else. Use `summary_table.csv` for any comparison.
