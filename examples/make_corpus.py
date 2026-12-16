"""Generate a seeded synthetic corpus of five document types plus a mixed inbox.

    python examples/make_corpus.py examples/data

All names, numbers and companies are made up. Templates deliberately share vocabulary
(contracts mention invoices, statements mention payments, resumes mention contracts) and
some documents get OCR-style typos, so the task is not trivially separable.
"""
import random
import sys
from pathlib import Path

rng = random.Random(42)
FIRST = ["Aarav", "Diya", "Kabir", "Meera", "Rohan", "Sana", "Vikram", "Ishita", "Arjun", "Nisha", "Omar", "Priya"]
LAST = ["Sharma", "Iyer", "Khan", "Patel", "Das", "Mehta", "Rao", "Kapoor", "Singh", "Nair"]
CO = ["Bluepine Traders", "Kestrel Foods", "Northwind Logistics", "Sunleaf Textiles", "Granite Labs",
      "Mango Retail", "Orbit Freight", "Tulip Pharma", "Quarry Software", "Lotus Interiors"]
CITY = ["Pune", "Jaipur", "Kochi", "Indore", "Nagpur", "Surat", "Mysuru", "Lucknow"]
FILLER = ["Please contact us if you have any questions.", "Thank you for your business.",
          "This document was generated electronically.", "Page 1 of 1.", "Regards, Accounts Team.",
          "All amounts are in INR.", "Kindly keep this for your records.", "Payment can be made by bank transfer."]


def name():
    return f"{rng.choice(FIRST)} {rng.choice(LAST)}"


def amt():
    return f"{rng.randint(500, 250000):,}.{rng.randint(0, 99):02d}"


def date():
    return f"{rng.randint(1, 28):02d}/{rng.randint(1, 12):02d}/2026"


def ocr(text, rate):
    out = []
    for ch in text:
        r = rng.random()
        if ch.isalpha() and r < rate:
            out.append(rng.choice(["", ch + ch, "l" if ch in "it" else "0" if ch == "o" else ch.swapcase()]))
        else:
            out.append(ch)
    return "".join(out)


def invoice():
    lines = [rng.choice(["TAX INVOICE", "Invoice", "INVOICE", "Bill of Supply"]), f"Invoice No: INV-{rng.randint(1000, 9999)}",
             f"Invoice Date: {date()}", f"Seller: {rng.choice(CO)}, {rng.choice(CITY)}", f"Bill To: {rng.choice(CO)}"]
    for _ in range(rng.randint(1, 4)):
        lines.append(f"{rng.choice(['Consulting hours', 'Steel brackets', 'Cotton fabric', 'Freight charges', 'Software licence', 'Packaging'])}"
                     f"  qty {rng.randint(1, 50)}  rate {amt()}  amount {amt()}")
    lines += [rng.choice(["CGST 9%", "IGST 18%", "SGST 9%"]) + f" {amt()}", f"Total amount due: {amt()}",
              f"Due date: {date()}", rng.choice(["Payment terms: net 30 days", "Please pay within 15 days", ""])]
    return lines


def contract():
    a, b = rng.sample(CO, 2)
    lines = [rng.choice(["SERVICES AGREEMENT", "Master Services Agreement", "Non-Disclosure Agreement", "Consulting Agreement"]),
             f"This Agreement is entered into on {date()} between {a} (the Client) and {b} (the Provider).",
             rng.choice(["WHEREAS the Client wishes to engage the Provider for the services described herein;", "The parties agree as follows:"]),
             "1. Term. This Agreement shall commence on the Effective Date and continue for twelve months unless terminated earlier.",
             rng.choice(["2. Fees. The Provider shall invoice the Client monthly and invoices are payable within 30 days.",
                         "2. Confidentiality. Each party shall keep the other party's Confidential Information secret."]),
             rng.choice(["3. Termination. Either party may terminate with 60 days written notice.",
                         "3. Liability. Neither party shall be liable for indirect or consequential damages."]),
             "4. Governing law. This Agreement is governed by the laws of India and the courts of " + rng.choice(CITY) + ".",
             f"IN WITNESS WHEREOF the parties have signed this Agreement. Signed: {name()}  Signed: {name()}"]
    return lines


def resume():
    role = rng.choice(["Data Analyst", "Software Engineer", "Accountant", "Sales Manager", "HR Executive", "Graphic Designer"])
    lines = [name(), f"{role} | {rng.choice(CITY)} | email available on request",
             rng.choice(["PROFESSIONAL SUMMARY", "Profile", "Summary"]),
             f"{role} with {rng.randint(1, 12)} years of experience in {rng.choice(['reporting', 'web development', 'audits and payables', 'B2B sales', 'recruitment', 'branding'])}.",
             rng.choice(["EXPERIENCE", "Work Experience", "Employment History"]),
             f"{rng.choice(CO)} - {role} ({rng.randint(2015, 2022)} - present)",
             rng.choice(["Led a team of five and improved turnaround by 20%.", "Worked on a six-month contract role for a retail client.",
                         "Prepared monthly invoices and reconciled vendor payments.", "Built dashboards used by senior management."]),
             rng.choice(["EDUCATION", "Education"]), f"{rng.choice(['B.Com', 'B.Tech', 'MBA', 'BA', 'M.Sc'])}, {rng.choice(CITY)} University",
             rng.choice(["SKILLS: Excel, SQL, communication", "Skills: Python, Git, teamwork", "Key skills: negotiation, CRM, Tally", "Languages: English, Hindi"])]
    return lines


def id_proof():
    kind = rng.choice(["pan", "voter", "dl"])
    n = name()
    if kind == "pan":
        num = "".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5)) + str(rng.randint(1000, 9999)) + rng.choice("ABCDEFGHJK")
        lines = ["INCOME TAX DEPARTMENT", "Permanent Account Number Card", num, f"Name: {n}", f"Father's Name: {name()}", f"Date of Birth: {date()}", "Signature"]
    elif kind == "voter":
        lines = ["ELECTION COMMISSION OF INDIA", "Elector Photo Identity Card", f"Elector's Name: {n}", f"Father's Name: {name()}",
                 f"Sex: {rng.choice(['Male', 'Female'])}", f"Date of Birth: {date()}", f"Address: {rng.randint(1, 300)} Main Road, {rng.choice(CITY)}"]
    else:
        lines = ["Driving Licence", "Union of India", f"Name: {n}", f"Date of Birth: {date()}", f"Valid till: {date()}",
                 f"Address: {rng.randint(1, 300)} Lake View, {rng.choice(CITY)}", "Class of vehicle: LMV MCWG", "Issuing authority signature"]
    return lines


def bank_statement():
    lines = [rng.choice(["ACCOUNT STATEMENT", "Statement of Account", "Bank Statement"]), f"Account holder: {name()}",
             f"Statement period: {date()} to {date()}", f"Opening balance: {amt()}"]
    for _ in range(rng.randint(3, 8)):
        lines.append(f"{date()}  {rng.choice(['UPI/payment to', 'NEFT credit from', 'ATM withdrawal', 'POS purchase', 'Interest credit', 'Payment received from'])} "
                     f"{rng.choice(CO)}  {rng.choice(['Dr', 'Cr'])} {amt()}  balance {amt()}")
    lines += [f"Closing balance: {amt()}", rng.choice(["Please report discrepancies within 30 days.", "This is a computer generated statement."])]
    return lines


KINDS = {"invoice": invoice, "contract": contract, "resume": resume, "id_proof": id_proof, "bank_statement": bank_statement}


def render(kind):
    lines = KINDS[kind]()
    rng.shuffle(lines[2:]) if kind == "bank_statement" and rng.random() < 0.3 else None
    lines += rng.sample(FILLER, rng.randint(0, 3))
    if rng.random() < 0.35:  # a scan with OCR noise, sometimes heavy
        return ocr("\n".join(lines), rate=rng.uniform(0.05, 0.30))
    if rng.random() < 0.25:  # only a fragment survived (first page cut, photo of one corner)
        keep = rng.randint(2, max(2, len(lines) // 2))
        start = rng.randint(0, len(lines) - keep)
        lines = lines[start:start + keep]
    return "\n".join(lines)


def main(out="examples/data", per_class=120):
    out = Path(out)
    for kind in KINDS:
        d = out / "corpus" / kind
        d.mkdir(parents=True, exist_ok=True)
        for i in range(per_class):
            (d / f"{kind}_{i:03d}.txt").write_text(render(kind), encoding="utf-8")
    inbox = out / "inbox"
    inbox.mkdir(parents=True, exist_ok=True)
    kinds = list(KINDS)
    for i in range(30):
        k = kinds[i % len(kinds)]
        body = render(k)
        if i % 6 == 0:
            (inbox / f"scan_{i:02d}.html").write_text("<html><body><p>" + body.replace("\n", "</p><p>") + "</p></body></html>", encoding="utf-8")
        elif i % 6 == 1:
            (inbox / f"mail_{i:02d}.eml").write_text(f"From: sender@example.com\nTo: inbox@example.com\nSubject: Document attached\n"
                                                     f"Content-Type: text/plain; charset=utf-8\n\n{body}\n", encoding="utf-8")
        else:
            (inbox / f"doc_{i:02d}.txt").write_text(body, encoding="utf-8")
    (inbox / "doc_02_copy.txt").write_bytes((inbox / "doc_02.txt").read_bytes())
    (inbox / "note.txt").write_text("see attached", encoding="utf-8")
    (inbox / "photo.jpg").write_bytes(b"\xff\xd8\xff\xe0 not really a jpeg")
    print(f"wrote {per_class * len(KINDS)} training documents and {len(list(inbox.iterdir()))} inbox files under {out}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "examples/data")
