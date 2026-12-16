"""docrouter train | evaluate | classify | route"""
from __future__ import annotations

import argparse
import json
import sys
from collections import Counter

from . import __version__
from .evaluate import evaluate, format_report
from .extract import read_text
from .model import DocModel
from .router import apply, load_corpus, plan, write_log


def _parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="docrouter", description="Classify documents, explain why, and route them to folders.")
    p.add_argument("--version", action="version", version=f"docrouter {__version__}")
    sub = p.add_subparsers(dest="cmd", required=True)
    t = sub.add_parser("train", help="train from a folder whose sub-folders are document types")
    t.add_argument("corpus")
    t.add_argument("--out", default="model.json")
    e = sub.add_parser("evaluate", help="hold-out evaluation on a labelled corpus")
    e.add_argument("corpus")
    e.add_argument("--min-confidence", type=float, default=0.6)
    e.add_argument("--json", action="store_true")
    c = sub.add_parser("classify", help="print the predicted type and the words that drove it")
    c.add_argument("model")
    c.add_argument("files", nargs="+")
    r = sub.add_parser("route", help="plan (default) or apply routing of an inbox folder")
    r.add_argument("model")
    r.add_argument("inbox")
    r.add_argument("--dest", required=True)
    r.add_argument("--min-confidence", type=float, default=0.6)
    r.add_argument("--apply", action="store_true", help="actually copy files (default is a dry run)")
    r.add_argument("--move", action="store_true", help="move instead of copy (with --apply)")
    r.add_argument("--log", help="write the routing decisions to this CSV")
    return p


def main(argv: list[str] | None = None) -> int:
    a = _parser().parse_args(argv)
    try:
        if a.cmd == "train":
            texts, labels, _ = load_corpus(a.corpus)
            DocModel.train(texts, labels).save(a.out)
            counts = ", ".join(f"{k} {v}" for k, v in sorted(Counter(labels).items()))
            print(f"trained on {len(texts)} documents ({counts}) -> {a.out}")
        elif a.cmd == "evaluate":
            texts, labels, _ = load_corpus(a.corpus)
            rep = evaluate(texts, labels, min_confidence=a.min_confidence)
            print(json.dumps(rep, indent=2) if a.json else format_report(rep), end="" if not a.json else "\n")
        elif a.cmd == "classify":
            m = DocModel.load(a.model)
            for f, p in zip(a.files, m.predict([read_text(f) for f in a.files])):
                why = ", ".join(t for t, _ in p.reasons)
                print(f"{f}: {p.label} ({p.confidence:.2f})  because: {why}")
        else:
            m = DocModel.load(a.model)
            ds = plan(m, a.inbox, a.dest, a.min_confidence)
            for d in ds:
                print(f"{d.source.name} -> {d.label}/{d.destination.name}  ({d.confidence:.2f}; {d.reason})")
            tally = Counter(d.label for d in ds)
            print("summary: " + ", ".join(f"{k} {v}" for k, v in sorted(tally.items())))
            if a.log:
                write_log(ds, a.log)
            if a.apply:
                n = apply(ds, move=a.move)
                print(f"{'moved' if a.move else 'copied'} {n} files into {a.dest}")
            else:
                print("dry run: nothing copied (add --apply)")
    except (ValueError, OSError) as exc:
        print(f"docrouter: error: {exc}", file=sys.stderr)
        return 2
    return 0
