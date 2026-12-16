import csv
import json
import subprocess
import sys
from pathlib import Path

import pytest

from docrouter.cli import main
from docrouter.evaluate import evaluate
from docrouter.extract import read_text
from docrouter.model import DocModel
from docrouter.router import REVIEW, UNSUPPORTED, apply, load_corpus, plan, write_log

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session")
def data(tmp_path_factory):
    out = tmp_path_factory.mktemp("data")
    subprocess.run([sys.executable, str(ROOT / "examples" / "make_corpus.py"), str(out)], check=True, capture_output=True)
    return out


@pytest.fixture(scope="session")
def model(data):
    texts, labels, _ = load_corpus(data / "corpus")
    return DocModel.train(texts, labels)


def test_extract_html_and_email(tmp_path):
    h = tmp_path / "a.html"
    h.write_text("<html><style>p{color:red}</style><body><p>Invoice&nbsp;No 12</p><script>x()</script></body></html>")
    assert read_text(h) == "Invoice No 12"
    e = tmp_path / "m.eml"
    e.write_text("From: a@example.com\nSubject: Your statement\nContent-Type: text/plain\n\nClosing balance 100\n")
    assert read_text(e).splitlines() == ["Your statement", "Closing balance 100"]
    with pytest.raises(ValueError):
        read_text(tmp_path / "x.pdf")


def test_corpus_labels_come_from_folders(data):
    texts, labels, paths = load_corpus(data / "corpus")
    assert len(texts) == 600 and set(labels) == {"invoice", "contract", "resume", "id_proof", "bank_statement"}
    assert all(Path(p).parent.name == lab for p, lab in zip(paths, labels))


def test_obvious_documents_are_classified_with_reasons(model):
    preds = model.predict([
        "TAX INVOICE Invoice No: INV-1 qty 3 rate 100 Total amount due CGST",
        "This Agreement is entered into between the parties. Governing law. Termination. IN WITNESS WHEREOF",
        "Statement of Account Opening balance NEFT credit Closing balance",
    ])
    assert [p.label for p in preds] == ["invoice", "contract", "bank_statement"]
    assert all(p.confidence > 0.6 and p.reasons for p in preds)
    assert abs(sum(preds[0].scores.values()) - 1) < 1e-3


def test_numbers_never_become_features_or_reasons(model):
    vocab = model.vec.vocabulary_
    assert vocab and not any(ch.isdigit() for t in vocab for ch in t)
    p = model.predict(["Permanent Account Number Card ABCDE1234F Name Date of Birth 01/02/1990"])[0]
    assert p.label == "id_proof"
    assert all(not any(ch.isdigit() for ch in t) for t, _ in p.reasons)


def test_json_model_round_trip_gives_identical_predictions(model, data, tmp_path):
    path = tmp_path / "m.json"
    model.save(path)
    assert json.loads(path.read_text())["format"] == "docrouter-model/1"
    loaded = DocModel.load(path)
    texts, _, _ = load_corpus(data / "corpus")
    a, b = model.predict(texts[::37]), loaded.predict(texts[::37])
    assert [p.label for p in a] == [p.label for p in b]
    assert all(abs(x.confidence - y.confidence) < 1e-3 for x, y in zip(a, b))


def test_tampered_model_file_is_rejected(model, tmp_path):
    d = model.to_dict()
    bad = dict(d, format="pickle")
    with pytest.raises(ValueError):
        DocModel.from_dict(bad)
    with pytest.raises(ValueError):
        DocModel.from_dict(dict(d, coef=[row[:-1] for row in d["coef"]]))


def test_training_needs_two_classes():
    with pytest.raises(ValueError):
        DocModel.train(["a b c", "a b d"], ["x", "x"])


def test_plan_routes_reviews_dedupes_and_skips_unsupported(model, data, tmp_path):
    ds = {d.source.name: d for d in plan(model, data / "inbox", tmp_path / "out", min_confidence=0.6)}
    assert ds["photo.jpg"].label == UNSUPPORTED
    assert ds["note.txt"].label == REVIEW and "too little text" in ds["note.txt"].reason
    assert ds["doc_02_copy.txt"].label == "_duplicates" or ds["doc_02.txt"].label == "_duplicates"
    assert ds["doc_02.txt"].label == "resume"
    assert not (tmp_path / "out").exists()  # planning never touches disk


def test_threshold_sends_low_confidence_to_review(model, data, tmp_path):
    strict = plan(model, data / "inbox", tmp_path / "o", min_confidence=0.999)
    loose = plan(model, data / "inbox", tmp_path / "o", min_confidence=0.0)
    count = lambda ds: sum(d.label == REVIEW for d in ds)
    assert count(strict) > count(loose)
    assert all("below" in d.reason for d in strict if d.label == REVIEW and d.confidence > 0)


def test_apply_copies_without_overwriting_and_writes_log(model, data, tmp_path):
    dest = tmp_path / "sorted"
    ds = plan(model, data / "inbox", dest)
    assert apply(ds) == len(ds)
    assert all(d.source.exists() and d.destination.exists() for d in ds)  # copy keeps originals
    with pytest.raises(FileExistsError):
        apply(ds)
    log = tmp_path / "log.csv"
    write_log(ds, log)
    rows = list(csv.DictReader(log.open()))
    assert len(rows) == len(ds) and {"label", "confidence", "reason", "sha256"} <= set(rows[0])


def test_name_collisions_get_a_suffix(model, tmp_path):
    inbox = tmp_path / "in"
    (inbox / "a").mkdir(parents=True)
    (inbox / "b").mkdir()
    (inbox / "a" / "inv.txt").write_text("TAX INVOICE Invoice No INV-1 qty 2 rate 50 total amount due CGST seller bill to")
    (inbox / "b" / "inv.txt").write_text("Invoice Invoice No INV-2 qty 9 rate 10 total amount due IGST seller bill to due date")
    ds = plan(model, inbox, tmp_path / "out")
    assert sorted(d.destination.name for d in ds) == ["inv-1.txt", "inv.txt"]


def test_evaluation_is_honest_about_errors(data):
    texts, labels, _ = load_corpus(data / "corpus")
    r = evaluate(texts, labels)
    assert r["test"] == 150 and 0.9 <= r["accuracy"] <= 1.0
    assert sum(map(sum, r["confusion"])) == 150
    assert r["auto_routed_accuracy"] >= r["accuracy"]  # the threshold trades coverage for precision


def test_cli_train_classify_route(data, tmp_path, capsys):
    m = tmp_path / "model.json"
    assert main(["train", str(data / "corpus"), "--out", str(m)]) == 0
    assert main(["classify", str(m), str(data / "inbox" / "mail_25.eml")]) == 0
    assert "invoice" in capsys.readouterr().out
    assert main(["route", str(m), str(data / "inbox"), "--dest", str(tmp_path / "s")]) == 0
    assert "dry run" in capsys.readouterr().out and not (tmp_path / "s").exists()
    assert main(["route", str(m), str(data / "inbox"), "--dest", str(tmp_path / "s"), "--apply"]) == 0
    assert (tmp_path / "s" / "_unsupported" / "photo.jpg").exists()
    assert main(["train", str(tmp_path / "empty_does_not_exist")]) == 2
