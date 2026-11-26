"""Machine-learning models: irrigation requirement + disease risk."""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor, RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score, mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .config import DISEASE_LABELS, FEATURES_DISEASE, FEATURES_IRRIGATION
from .simulator import sample_training_data

MODEL_DIR = Path(__file__).resolve().parent.parent / "models"


def train(n: int = 12000, seed: int = 0, save: bool = True) -> dict:
    df = sample_training_data(n, seed)
    tr, te = train_test_split(df, test_size=0.2, random_state=seed)

    irr = GradientBoostingRegressor(n_estimators=250, max_depth=4, learning_rate=0.08,
                                    random_state=seed)
    irr.fit(tr[FEATURES_IRRIGATION], tr["irrigation_mm"])
    p = irr.predict(te[FEATURES_IRRIGATION])

    dis = RandomForestClassifier(n_estimators=200, max_depth=10, random_state=seed,
                                 class_weight="balanced")
    dis.fit(tr[FEATURES_DISEASE], tr["disease_class"])
    q = dis.predict(te[FEATURES_DISEASE])

    # "Should we irrigate at all?" decision quality at the 8 mm action threshold
    act_true, act_pred = te["irrigation_mm"].values >= 8, p >= 8

    metrics = dict(
        n_samples=int(n), n_train=int(len(tr)), n_test=int(len(te)),
        irrigation=dict(
            mae_mm=float(mean_absolute_error(te["irrigation_mm"], p)),
            r2=float(r2_score(te["irrigation_mm"], p)),
            irrigate_decision_accuracy=float(accuracy_score(act_true, act_pred)),
            irrigate_decision_f1=float(f1_score(act_true, act_pred)),
            baseline_mae_mm=float(mean_absolute_error(
                te["irrigation_mm"], np.full(len(te), tr["irrigation_mm"].mean()))),
        ),
        disease=dict(
            accuracy=float(accuracy_score(te["disease_class"], q)),
            macro_f1=float(f1_score(te["disease_class"], q, average="macro")),
            class_share=[float((df["disease_class"] == i).mean()) for i in range(3)],
        ),
        feature_importance_irrigation=dict(zip(FEATURES_IRRIGATION, map(float, irr.feature_importances_))),
        feature_importance_disease=dict(zip(FEATURES_DISEASE, map(float, dis.feature_importances_))),
    )
    if save:
        MODEL_DIR.mkdir(exist_ok=True)
        joblib.dump(irr, MODEL_DIR / "irrigation_gbr.joblib")
        joblib.dump(dis, MODEL_DIR / "disease_rf.joblib")
        (MODEL_DIR / "metrics.json").write_text(json.dumps(metrics, indent=2))
    return metrics


class ModelBundle:
    """Loads trained models, training them first if they are missing."""

    def __init__(self):
        if not (MODEL_DIR / "irrigation_gbr.joblib").exists():
            train()
        self.irr = joblib.load(MODEL_DIR / "irrigation_gbr.joblib")
        self.dis = joblib.load(MODEL_DIR / "disease_rf.joblib")

    def irrigation_mm(self, r: dict) -> float:
        x = pd.DataFrame([[r[k] for k in FEATURES_IRRIGATION]], columns=FEATURES_IRRIGATION)
        return float(max(0.0, self.irr.predict(x)[0]))

    def disease_proba(self, r: dict) -> dict:
        x = pd.DataFrame([[r[k] for k in FEATURES_DISEASE]], columns=FEATURES_DISEASE)
        proba = self.dis.predict_proba(x)[0]
        full = {label: 0.0 for label in DISEASE_LABELS}
        for cls, pr in zip(self.dis.classes_, proba):
            full[DISEASE_LABELS[int(cls)]] = float(pr)
        return full
