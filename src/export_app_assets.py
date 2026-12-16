"""Export what the Streamlit app needs, so the public app never needs data/.

    python -m src.export_app_assets

Requires the train/test split in data/ (created by notebook 01). Writes:

    app/assets/xgb_model.json       trained XGBoost model (same as notebook 01)
    app/assets/encoders.json        category -> integer codes used by the model
    app/assets/test_predictions.csv one row per test example: features, true label,
                                    every model's prediction, XGBoost probability
"""
import json
from pathlib import Path

import pandas as pd
import xgboost as xgb

from src.baselines import CATEGORICAL, FEATURES, encode

ROOT = Path(__file__).resolve().parent.parent
DATA, RESULTS, ASSETS = ROOT / "data", ROOT / "results", ROOT / "app" / "assets"

# Display name -> raw predictions file (same set as make_results_table)
LLM_RUNS = {
    "Nano 4B zero-shot": "week3_zeroshot_raw.csv",
    "Nano 4B few-shot": "week3_fewshot_raw.csv",
    "Nano 4B fine-tuned (LoRA)": "finetune_raw.csv",
    "Nano 30B zero-shot (reasoning on)": "week4_zeroshot_raw.csv",
    "Nano 30B few-shot (reasoning on)": "week4_fewshot_raw.csv",
    "Nano 30B zero-shot (reasoning off)": "week4_nothink_raw.csv",
}


def main() -> None:
    train = pd.read_csv(DATA / "week3_train_5000.csv")
    test = pd.read_csv(DATA / "week3_test_5000.csv")
    ASSETS.mkdir(parents=True, exist_ok=True)

    # Same encoding and hyperparameters as src/baselines.py / notebook 01
    X_train, X_test = encode(train, test)
    model = xgb.XGBClassifier(n_estimators=100, learning_rate=0.1, max_depth=6,
                              random_state=42, eval_metric="logloss", verbosity=0)
    model.fit(X_train, train["label"])
    model.save_model(ASSETS / "xgb_model.json")

    encoders = {col: sorted(train[col].astype(str).unique().tolist()) for col in CATEGORICAL}
    encoders["_features"] = FEATURES
    encoders["_age_range"] = [int(train["age"].min()), int(train["age"].max())]
    (ASSETS / "encoders.json").write_text(json.dumps(encoders, indent=1))

    out = test[FEATURES + ["label_name"]].rename(columns={"label_name": "true_label"}).copy()
    out.insert(0, "row_id", range(len(out)))
    base = pd.read_csv(RESULTS / "baseline_predictions.csv")
    assert (base["true_label"].values == out["true_label"].values).all()
    out["Random Forest"] = base["Random Forest"].values
    out["XGBoost"] = ["college" if p == 1 else "not_college" for p in model.predict(X_test)]
    out["xgb_prob_college"] = model.predict_proba(X_test)[:, 1].round(4)
    assert (out["XGBoost"].values == base["XGBoost"].values).all(), "XGBoost no longer reproduces"
    for name, fname in LLM_RUNS.items():
        path = RESULTS / fname
        if not path.exists():
            continue
        df = pd.read_csv(path)
        assert (df["true_label"].values == out["true_label"].values).all(), fname
        out[name] = df["pred_label"].where(df["pred_label"].isin(["college", "not_college"]), "unparsed").values
    out.to_csv(ASSETS / "test_predictions.csv", index=False)
    print(f"Wrote {len(out)} rows x {out.shape[1]} columns and the XGBoost model to {ASSETS.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
