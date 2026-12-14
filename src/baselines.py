"""Random Forest and XGBoost baselines, exactly as trained in 01_baselines.ipynb.

Same features, label encoding, hyperparameters and seeds, so the numbers
reproduce: RF 64.39%, XGBoost 70.89% accuracy on the 615-row test split.
"""
import pandas as pd
import xgboost as xgb
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

FEATURES = ["age", "sex", "marital_status", "occupation", "state"]
CATEGORICAL = ["sex", "marital_status", "occupation", "state"]


def encode(df_train: pd.DataFrame, df_test: pd.DataFrame):
    X_train, X_test = df_train[FEATURES].copy(), df_test[FEATURES].copy()
    for col in CATEGORICAL:
        le = LabelEncoder()
        X_train[col] = le.fit_transform(X_train[col].astype(str))
        known = set(le.classes_)
        X_test[col] = X_test[col].astype(str).map(
            lambda x: le.transform([x])[0] if x in known else -1
        )
    return X_train, X_test


def train_baselines(df_train: pd.DataFrame, df_test: pd.DataFrame) -> pd.DataFrame:
    """Return per-row test predictions (as ``college`` / ``not_college``) for RF and XGBoost."""
    X_train, X_test = encode(df_train, df_test)
    y_train = df_train["label"]
    models = {
        "Random Forest": RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
        "XGBoost": xgb.XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=6,
            random_state=42, eval_metric="logloss", verbosity=0,
        ),
    }
    out = pd.DataFrame({"row_id": range(len(df_test)), "true_label": df_test["label_name"].values})
    for name, model in models.items():
        model.fit(X_train, y_train)
        pred = model.predict(X_test)
        out[name] = ["college" if p == 1 else "not_college" for p in pred]
        out[f"{name} prob_college"] = model.predict_proba(X_test)[:, 1].round(4)
    return out
