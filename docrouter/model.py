"""TF-IDF + logistic regression classifier with explanations and a JSON (not pickle) model file."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression

FORMAT = "docrouter-model/1"
VEC_PARAMS = dict(lowercase=True, stop_words="english", ngram_range=(1, 2), min_df=2, max_df=0.9, sublinear_tf=True,
                  token_pattern=r"(?u)\b[a-zA-Z][a-zA-Z]+\b")
# Only alphabetic tokens are features, so ID numbers, account numbers and amounts never become
# model features and never appear in an explanation.
_DIGITS = re.compile(r"\d")


def _logreg(c: float) -> LogisticRegression:
    # scikit-learn 1.10 renamed C to alpha (= 1/C); support both old and new releases.
    if "alpha" in LogisticRegression().get_params():
        return LogisticRegression(alpha=1.0 / c, max_iter=2000, class_weight="balanced")
    return LogisticRegression(C=c, max_iter=2000, class_weight="balanced")


@dataclass
class Prediction:
    label: str
    confidence: float
    scores: dict[str, float]
    reasons: list[tuple[str, float]]


class DocModel:
    def __init__(self, vectorizer: TfidfVectorizer, clf: LogisticRegression):
        self.vec = vectorizer
        self.clf = clf

    @property
    def labels(self) -> list[str]:
        return [str(c) for c in self.clf.classes_]

    @classmethod
    def train(cls, texts: list[str], labels: list[str], c: float = 4.0) -> "DocModel":
        if len(set(labels)) < 2:
            raise ValueError("need at least two document types to train")
        vec = TfidfVectorizer(**VEC_PARAMS)
        x = vec.fit_transform(texts)
        clf = _logreg(c)
        clf.fit(x, labels)
        return cls(vec, clf)

    def predict(self, texts: list[str], top_k: int = 5) -> list[Prediction]:
        x = self.vec.transform(texts)
        proba = self.clf.predict_proba(x)
        terms = self.vec.get_feature_names_out()
        out = []
        for i in range(x.shape[0]):
            j = int(np.argmax(proba[i]))
            row = x.getrow(i)
            coef = self.clf.coef_[j] if len(self.labels) > 2 else (self.clf.coef_[0] if j == 1 else -self.clf.coef_[0])
            contrib = {terms[k]: float(v * coef[k]) for k, v in zip(row.indices, row.data)}
            reasons = sorted(((t, round(s, 4)) for t, s in contrib.items() if s > 0), key=lambda r: -r[1])[:top_k]
            out.append(Prediction(self.labels[j], float(proba[i][j]),
                                  {lab: round(float(p), 4) for lab, p in zip(self.labels, proba[i])}, reasons))
        return out

    # ---- persistence: plain JSON so loading a model file can never run code ----
    def to_dict(self) -> dict:
        return {
            "format": FORMAT,
            "labels": self.labels,
            "vocabulary": {k: int(v) for k, v in self.vec.vocabulary_.items()},
            "idf": self.vec.idf_.round(6).tolist(),
            "coef": self.clf.coef_.round(6).tolist(),
            "intercept": self.clf.intercept_.round(6).tolist(),
        }

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict()), encoding="utf-8")

    @classmethod
    def from_dict(cls, d: dict) -> "DocModel":
        if d.get("format") != FORMAT:
            raise ValueError(f"not a {FORMAT} file")
        vocab = d["vocabulary"]
        if any(_DIGITS.search(t) for t in vocab):
            raise ValueError("model vocabulary contains digits; refusing to load")
        vec = TfidfVectorizer(**{**VEC_PARAMS, "min_df": 1, "max_df": 1.0}, vocabulary=vocab)
        vec.idf_ = np.asarray(d["idf"], dtype=float)
        clf = LogisticRegression()
        clf.classes_ = np.asarray(d["labels"])
        clf.coef_ = np.asarray(d["coef"], dtype=float)
        clf.intercept_ = np.asarray(d["intercept"], dtype=float)
        if clf.coef_.shape[1] != len(vocab) or len(vec.idf_) != len(vocab):
            raise ValueError("model file is inconsistent: vocabulary and weights differ in size")
        return cls(vec, clf)

    @classmethod
    def load(cls, path: str | Path) -> "DocModel":
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
