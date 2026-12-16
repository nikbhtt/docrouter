# docrouter

Sort a shared inbox of documents automatically. `docrouter` reads each incoming file (text, HTML or email), decides whether it is an **invoice, contract, resume, ID proof or bank statement**, tells you which words drove that decision, and copies it into the right folder. Anything it is unsure about goes to a `_review` folder for a person instead of being filed wrongly.

Small offices, accounts teams and HR desks spend time every day opening attachments just to decide where they belong. Most of those decisions are easy; the hard part is not getting the unclear ones wrong. That is what this tool is built around.

## What it does

- **Train** a TF-IDF + logistic regression model from a folder whose sub-folders are your document types. Add a type by adding a folder.
- **Explain** every prediction: the top words and phrases that pushed it towards the chosen type.
- **Route** an inbox with a confidence threshold. Low-confidence files, near-empty files, exact duplicates (by SHA-256) and unsupported file types each get their own folder.
- **Dry run by default.** Nothing is copied until you add `--apply`; files are copied (or moved with `--move`), never overwritten, and name clashes get a suffix. `--log` writes a CSV of every decision for audit.
- **Evaluate** on a held-out split: accuracy, per-class precision and recall, confusion matrix, and how many documents the threshold would route automatically and how accurate those are.

## Quick start

```bash
pip install -e .[test]
python examples/make_corpus.py examples/data            # synthetic training corpus + a mixed inbox
docrouter evaluate examples/data/corpus
docrouter train examples/data/corpus --out model.json
docrouter classify model.json examples/data/inbox/mail_25.eml
docrouter route model.json examples/data/inbox --dest sorted --log routing.csv          # dry run
docrouter route model.json examples/data/inbox --dest sorted --log routing.csv --apply  # copy files
```

## Results on the synthetic corpus

600 generated documents (120 per type) with shared vocabulary across types, OCR-style typos on about a third of them and fragments on a quarter. Held-out split of 150:

```
train 450  test 150  accuracy 0.987
auto-routed at threshold: 94.7% of test docs, accuracy on those 1.000

class            precision  recall     f1    n
bank_statement       1.000   0.967  0.983   30
contract             1.000   1.000  1.000   30
id_proof             0.968   1.000  0.984   30
invoice              1.000   0.967  0.983   30
resume               0.968   1.000  0.984   30
```

The two mistakes were both below the 0.6 threshold, so in routing they would have gone to `_review` rather than the wrong folder. Real documents are messier than generated ones; run `docrouter evaluate` on a labelled sample of your own files before trusting a threshold.

Routing the 33-file sample inbox:

```
mail_25.eml -> invoice/mail_25.eml  (0.96; matched on: qty, rate, qty rate, invoice, inv)
doc_02_copy.txt -> _duplicates/doc_02_copy.txt  (1.00; same bytes as doc_02.txt)
doc_08.txt -> _review/doc_08.txt  (0.57; best guess id_proof at 0.57 is below 0.60)
note.txt -> _review/note.txt  (0.00; too little text to classify)
photo.jpg -> _unsupported/photo.jpg  (0.00; file type .jpg not supported)
summary: _duplicates 1, _review 3, _unsupported 1, bank_statement 6, contract 6, id_proof 5, invoice 6, resume 5
```

Numbers can shift slightly between scikit-learn versions.

## Design choices

- **A review queue instead of forced answers.** A filing mistake costs more than a manual look, so the threshold trades coverage for precision, and the evaluation reports both.
- **Words only, never numbers.** The tokenizer only keeps alphabetic tokens. ID numbers, account numbers and amounts never become model features, so they cannot leak into the model file or into an explanation.
- **Model saved as JSON, not pickle.** Loading a pickle can run arbitrary code. The model file is plain JSON (vocabulary, IDF weights, coefficients), checked for consistency on load, and diffable in git.
- **Linear model on purpose.** It trains in about a second, needs no GPU, and its explanations are exact contributions rather than approximations.
- **Synthetic data only.** Every document in `examples/` is generated with made-up names and numbers.

## Limits

- Text-based files only (`.txt`, `.md`, `.csv`, `.html`, `.eml`). Scanned PDFs and images need OCR first.
- One label per document; a combined "invoice plus contract" PDF gets whichever dominates.

## Layout

```
docrouter/extract.py    text from txt, html and email (including text attachments)
docrouter/model.py      TF-IDF + logistic regression, explanations, JSON save/load
docrouter/router.py     corpus loading, routing plan, apply, CSV log
docrouter/evaluate.py   held-out metrics and report
docrouter/cli.py        train | evaluate | classify | route
examples/make_corpus.py seeded synthetic corpus and inbox
tests/                  pytest suite
```

## License

MIT
