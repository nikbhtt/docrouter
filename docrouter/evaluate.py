"""Held-out evaluation: accuracy, per-class precision/recall and a confusion matrix."""
from __future__ import annotations

from sklearn.metrics import confusion_matrix, precision_recall_fscore_support
from sklearn.model_selection import train_test_split

from .model import DocModel


def evaluate(texts: list[str], labels: list[str], test_size: float = 0.25, seed: int = 0,
             min_confidence: float = 0.6) -> dict:
    xtr, xte, ytr, yte = train_test_split(texts, labels, test_size=test_size, random_state=seed, stratify=labels)
    model = DocModel.train(xtr, ytr)
    preds = model.predict(xte)
    yhat = [p.label for p in preds]
    classes = model.labels
    prec, rec, f1, sup = precision_recall_fscore_support(yte, yhat, labels=classes, average=None, zero_division=0)
    confident = [(p.label, y) for p, y in zip(preds, yte) if p.confidence >= min_confidence]
    return {
        "train": len(xtr), "test": len(xte),
        "accuracy": round(sum(a == b for a, b in zip(yhat, yte)) / len(yte), 4),
        "per_class": {c: {"precision": round(float(p), 3), "recall": round(float(r), 3), "f1": round(float(f), 3),
                          "support": int(s)} for c, p, r, f, s in zip(classes, prec, rec, f1, sup)},
        "labels": classes,
        "confusion": confusion_matrix(yte, yhat, labels=classes).tolist(),
        "auto_routed": round(len(confident) / len(yte), 4),
        "auto_routed_accuracy": round(sum(a == b for a, b in confident) / len(confident), 4) if confident else None,
    }


def format_report(r: dict) -> str:
    lines = [f"train {r['train']}  test {r['test']}  accuracy {r['accuracy']:.3f}",
             f"auto-routed at threshold: {r['auto_routed']:.1%} of test docs, "
             f"accuracy on those {r['auto_routed_accuracy']:.3f}" if r["auto_routed_accuracy"] is not None
             else "auto-routed at threshold: none",
             "", f"{'class':<16}{'precision':>10}{'recall':>8}{'f1':>7}{'n':>5}"]
    for c, m in r["per_class"].items():
        lines.append(f"{c:<16}{m['precision']:>10.3f}{m['recall']:>8.3f}{m['f1']:>7.3f}{m['support']:>5}")
    w = max(len(c) for c in r["labels"]) + 2
    lines += ["", "confusion (rows = actual, cols = predicted)", " " * w + "".join(f"{c[:6]:>8}" for c in r["labels"])]
    for c, row in zip(r["labels"], r["confusion"]):
        lines.append(f"{c:<{w}}" + "".join(f"{v:>8}" for v in row))
    return "\n".join(lines) + "\n"
