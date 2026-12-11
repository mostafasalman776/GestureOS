import os
import time
from dataclasses import dataclass
from typing import Any

import joblib
import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold, cross_val_predict
from sklearn.neighbors import KNeighborsClassifier
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from .features import extract
from .poses import POSES, rules_classify
from .settings import Settings


@dataclass
class Result:
    accuracy: float
    macro_f1: float
    predict_ms: float
    confusion: np.ndarray  # row-normalized %, POSES order
    estimator: Any  # None for "Rules only"


def _models():
    return {
        "SVM (RBF)": make_pipeline(StandardScaler(), SVC(C=10, probability=True, random_state=0)),
        "Random forest": RandomForestClassifier(n_estimators=100, random_state=0),
        "k-NN, k = 5": make_pipeline(StandardScaler(), KNeighborsClassifier(5)),
        # ~1 ms per prediction against ~14 ms for the forest on the team laptop, which matters at 2 hands x 30 fps
        "Small neural net": make_pipeline(StandardScaler(), MLPClassifier((64,), max_iter=500, random_state=0)),
    }


def _result(y, pred, one_sample, estimator):
    t = time.perf_counter()
    for _ in range(10):
        one_sample()
    ms = (time.perf_counter() - t) * 100  # 10 runs -> ms per run
    cm = confusion_matrix(y, pred, labels=POSES).astype(float)
    rows = cm.sum(axis=1, keepdims=True)
    cm = np.divide(cm * 100, rows, out=np.zeros_like(cm), where=rows > 0)
    return Result(accuracy_score(y, pred), f1_score(y, pred, labels=np.unique(y), average="macro", zero_division=0),
                  ms, cm, estimator)


def compare(X, y, groups):
    if len(set(groups)) >= 2:
        cv = LeaveOneGroupOut()
    else:
        cv = StratifiedKFold(min(5, np.unique(y, return_counts=True)[1].min()), shuffle=True, random_state=0)
    out = {}
    for name, est in _models().items():
        pred = cross_val_predict(est, X, y, cv=cv, groups=groups)
        est.fit(X, y)
        out[name] = _result(y, pred, lambda: est.predict(X[:1]), est)
    s = Settings()
    rules = lambda r: rules_classify(r[:63].reshape(21, 3), s)[0]  # noqa: E731
    out["Rules only"] = _result(y, [rules(r) for r in X], lambda: rules(X[0]), None)
    return out


class PoseModel:
    def __init__(self, estimator):
        self.estimator = estimator

    def predict(self, lm):
        p = self.estimator.predict_proba(extract(lm)[None])[0]
        i = int(np.argmax(p))
        return str(self.estimator.classes_[i]), float(p[i])


def save(estimator, path):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    joblib.dump(estimator, path)


def load(path):
    return PoseModel(joblib.load(path)) if os.path.exists(path) else None
