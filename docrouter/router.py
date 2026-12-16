"""Load a labelled corpus, plan where each inbox file goes, and carry the plan out safely."""
from __future__ import annotations

import csv
import hashlib
import shutil
from dataclasses import dataclass
from pathlib import Path

from .extract import SUPPORTED, read_text
from .model import DocModel

REVIEW = "_review"
UNSUPPORTED = "_unsupported"
MIN_CHARS = 40


def load_corpus(root: str | Path) -> tuple[list[str], list[str], list[str]]:
    """Each sub-folder of root is a label; every supported file inside is one example."""
    texts, labels, paths = [], [], []
    for folder in sorted(p for p in Path(root).iterdir() if p.is_dir()):
        for f in sorted(folder.rglob("*")):
            if f.is_file() and f.suffix.lower() in SUPPORTED:
                texts.append(read_text(f))
                labels.append(folder.name)
                paths.append(str(f))
    if not texts:
        raise ValueError(f"no training documents found under {root}")
    return texts, labels, paths


@dataclass
class Decision:
    source: Path
    label: str
    confidence: float
    destination: Path
    reason: str
    sha256: str


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _free_name(folder: Path, name: str, taken: set[Path]) -> Path:
    cand = folder / name
    stem, suffix, n = Path(name).stem, Path(name).suffix, 1
    while cand.exists() or cand in taken:
        cand = folder / f"{stem}-{n}{suffix}"
        n += 1
    return cand


def plan(model: DocModel, inbox: str | Path, dest: str | Path, min_confidence: float = 0.6) -> list[Decision]:
    """Decide a destination for every file in the inbox. Nothing on disk changes here."""
    inbox, dest = Path(inbox), Path(dest)
    files = sorted(f for f in inbox.rglob("*") if f.is_file())
    decisions: list[Decision] = []
    taken: set[Path] = set()
    seen: dict[str, Path] = {}
    readable: list[tuple[Path, str, str]] = []
    for f in files:
        digest = _sha256(f)
        if f.suffix.lower() not in SUPPORTED:
            target = _free_name(dest / UNSUPPORTED, f.name, taken)
            decisions.append(Decision(f, UNSUPPORTED, 0.0, target, f"file type {f.suffix or '(none)'} not supported", digest))
            taken.add(target)
            continue
        readable.append((f, read_text(f), digest))
    preds = model.predict([t for _, t, _ in readable]) if readable else []
    for (f, text, digest), p in zip(readable, preds):
        if digest in seen:
            label, why = "_duplicates", f"same bytes as {seen[digest].name}"
            conf = 1.0
        elif len(text) < MIN_CHARS:
            label, why, conf = REVIEW, "too little text to classify", 0.0
        elif p.confidence < min_confidence:
            label, conf = REVIEW, p.confidence
            why = f"best guess {p.label} at {p.confidence:.2f} is below {min_confidence:.2f}"
        else:
            label, conf = p.label, p.confidence
            why = "matched on: " + ", ".join(t for t, _ in p.reasons) if p.reasons else "model score"
        seen.setdefault(digest, f)
        target = _free_name(dest / label, f.name, taken)
        taken.add(target)
        decisions.append(Decision(f, label, round(conf, 4), target, why, digest))
    return decisions


def apply(decisions: list[Decision], move: bool = False) -> int:
    """Copy (default) or move each file to its destination. Never overwrites an existing file."""
    done = 0
    for d in decisions:
        d.destination.parent.mkdir(parents=True, exist_ok=True)
        if d.destination.exists():
            raise FileExistsError(f"refusing to overwrite {d.destination}")
        (shutil.move if move else shutil.copy2)(str(d.source), str(d.destination))
        done += 1
    return done


def write_log(decisions: list[Decision], path: str | Path) -> None:
    with Path(path).open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["source", "label", "confidence", "destination", "reason", "sha256"])
        for d in decisions:
            w.writerow([d.source, d.label, f"{d.confidence:.4f}", d.destination, d.reason, d.sha256])
