"""Build the final results table and headline chart from saved predictions.

    python -m src.make_results_table

Reads the raw per-row LLM outputs in results/*_raw.csv and the baseline
predictions in results/baseline_predictions.csv (regenerated from data/ when the
split files are present). Writes:

    results/summary_table.csv      one row per model, strict scoring + 95% CI
    results/significance_vs_xgboost.csv   paired McNemar test of each model vs XGBoost
    results/headline_accuracy.png  accuracy with 95% CIs
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from src.evaluate import evaluate_predictions, mcnemar_test

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
DATA = ROOT / "data"

LLM_RUNS = {
    "Nano 4B zero-shot": "week3_zeroshot_raw.csv",
    "Nano 4B few-shot": "week3_fewshot_raw.csv",
    "Nano 30B zero-shot (reasoning on)": "week4_zeroshot_raw.csv",
    "Nano 30B few-shot (reasoning on)": "week4_fewshot_raw.csv",
    "Nano 30B zero-shot (reasoning off)": "week4_nothink_raw.csv",
}
# Added automatically once notebooks/06_finetune_lora.ipynb has been run
OPTIONAL_LLM_RUNS = {
    "Nano 4B fine-tuned (LoRA)": "finetune_raw.csv",
}
BASELINES = ["Random Forest", "XGBoost"]


def load_baseline_predictions() -> pd.DataFrame:
    path = RESULTS / "baseline_predictions.csv"
    train, test = DATA / "week3_train_5000.csv", DATA / "week3_test_5000.csv"
    if train.exists() and test.exists():
        from src.baselines import train_baselines
        preds = train_baselines(pd.read_csv(train), pd.read_csv(test))
        preds.to_csv(path, index=False)
        print(f"Retrained baselines -> {path.relative_to(ROOT)}")
    return pd.read_csv(path)


def main() -> None:
    base = load_baseline_predictions()
    y_true = base["true_label"].values
    preds = {name: base[name].values for name in BASELINES}
    latency = {name: None for name in BASELINES}
    runs = dict(LLM_RUNS)
    runs.update({k: v for k, v in OPTIONAL_LLM_RUNS.items() if (RESULTS / v).exists()})
    for name, fname in runs.items():
        df = pd.read_csv(RESULTS / fname)
        if not (df["true_label"].values == y_true).all():
            raise ValueError(f"{fname} is not aligned with the baseline test split")
        preds[name] = df["pred_label"].values
        latency[name] = df["time_ms"].mean()

    rows, sig = [], []
    for name, p in preds.items():
        m = evaluate_predictions(y_true, p)
        rows.append({"model": name, **{k: round(v, 4) if isinstance(v, float) else v for k, v in m.items()},
                     "ms_per_row": None if latency[name] is None else round(latency[name])})
        if name != "XGBoost":
            t = mcnemar_test(y_true, p, preds["XGBoost"])
            sig.append({"model": name, "accuracy_diff_vs_xgb": round(m["accuracy"] - evaluate_predictions(y_true, preds["XGBoost"])["accuracy"], 4),
                        "only_this_model_right": t["a_only_right"], "only_xgb_right": t["b_only_right"],
                        "mcnemar_p": round(t["p_value"], 4)})

    table = pd.DataFrame(rows)
    table.to_csv(RESULTS / "summary_table.csv", index=False)
    pd.DataFrame(sig).to_csv(RESULTS / "significance_vs_xgboost.csv", index=False)
    print(table[["model", "accuracy", "acc_ci_low", "acc_ci_high", "macro_f1", "balanced_accuracy", "unparsed"]].to_string(index=False))
    print()
    print(pd.DataFrame(sig).to_string(index=False))
    plot(table)


def plot(table: pd.DataFrame) -> None:
    t = table.sort_values("accuracy")
    llm_color, ml_color, ft_color = "#257de0", "#f47230", "#00b894"
    fine_tuned = set(OPTIONAL_LLM_RUNS)
    colors = [ml_color if m in BASELINES else ft_color if m in fine_tuned else llm_color for m in t["model"]]
    fig, ax = plt.subplots(figsize=(8, 4.2), dpi=150)
    y = range(len(t))
    ax.hlines(y, t["acc_ci_low"], t["acc_ci_high"], color="#9c9c9c", lw=2, zorder=1)
    ax.scatter(t["accuracy"], y, color=colors, s=70, zorder=2, edgecolor="white", linewidth=2)
    for yi, (acc, hi) in enumerate(zip(t["accuracy"], t["acc_ci_high"])):
        ax.text(hi + 0.006, yi, f"{acc:.1%}", va="center", fontsize=9, color="#191919")
    ax.set_yticks(list(y), t["model"], fontsize=9, color="#191919")
    ax.axvline(0.5, color="#cccccc", lw=1, ls=":")
    ax.set_xlim(0.48, 0.82)
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
    ax.tick_params(axis="x", colors="#666666", labelsize=8)
    ax.grid(axis="x", color="#eeeeee")
    for s in ["top", "right", "left"]:
        ax.spines[s].set_visible(False)
    ax.spines["bottom"].set_color("#cccccc")
    ax.set_xlabel("Test accuracy (615 rows), bars = 95% confidence interval", fontsize=9, color="#666666")
    ax.scatter([], [], color=llm_color, label="Nemotron Nano (prompted only, no fine-tuning)")
    if any(m in fine_tuned for m in t["model"]):
        ax.scatter([], [], color=ft_color, label="Nemotron Nano 4B, LoRA fine-tuned (1,000 rows)")
    ax.scatter([], [], color=ml_color, label="Classical ML (trained on 2,460 rows)")
    ax.legend(loc="upper left", fontsize=8, frameon=False)
    ax.set_title("Education-level classification: Nemotron Nano vs. classical ML",
                 fontsize=11, loc="left", color="#191919")
    fig.tight_layout()
    fig.savefig(RESULTS / "headline_accuracy.png")
    print(f"Saved {RESULTS.relative_to(ROOT) / 'headline_accuracy.png'}")


if __name__ == "__main__":
    main()
