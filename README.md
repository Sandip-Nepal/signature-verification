# WireDesk — Signature Verification

An interactive demo of AI **signature presence & consistency analysis** for
banking documents. It compares a submitted signature against the customer's
reference signature on file, auto-approves strong matches, and routes anything
suspicious — forgeries, wrong signer, or missing signatures — to human review.

Runs fully **offline**: classical computer-vision scoring, no cloud services,
no trained model, no internet. Every score on screen is real, not scripted.

---

## Why this exists

Retail banks process millions of signed documents a year — loan agreements,
direct-debit mandates, wire-transfer authorisations, account mandates, and
power-of-attorney forms. Today this is verified manually:

- **Slow** — 5–10 minutes per document, across 20–40 pages per transaction.
- **Error-prone** — staff miss absent signatures 15–20% of the time.
- **Costly** — documents returned for missing signatures cost $25–50 each to
  reprocess, and signature forgery costs U.S. banks ~$1.3B annually.

Inconsistent signatures on high-value transactions (wire transfers, property
charges) are a primary fraud vector.

**Targeted outcomes:** 85% fewer signature-related processing errors, 60% lower
document return rate, and stronger fraud detection on high-value transactions.

---

## Quick start

Requires **Python 3.10+**. A virtual environment lives in `.venv/`.

```bash
# activate the venv (Windows / PowerShell)
.venv\Scripts\Activate.ps1

# install (only 6 packages — no Azure, no PyTorch)
pip install -r requirements.txt

# one-time: generate the sample signatures
python app/make_samples.py

# run it, then open http://localhost:8000
uvicorn app.main:app --port 8000
```

---

## Using the demo

Pick a **customer** (their reference signature is "on file"), a **document
type** (sets the strictness), and a **submitted signature**, then click
**Verify signature**. The result shows a colour-coded decision, a match-
confidence score with the auto-approve threshold marked, the underlying
metrics, and the two signatures side by side. You can also upload your own
signature image.

### Suggested 2-minute presentation script

Use one customer on **Wire Transfer Authorization** and walk the buttons:

| Click | Result | The point |
|-------|--------|-----------|
| **Genuine signature** | 🟢 Auto-Approved (~80%) | "A real signature clears instantly — no staff time." |
| **Forgery attempt** | 🟠 Manual Review (~64%) | "A close imitation is held for a reviewer, not auto-approved." |
| **Wrong customer** | 🟠 Manual Review (~63%) | "Someone else's signature is caught too." |
| **Blatant mismatch** | 🔴 Fraud Flagged (~25%) | "A gross mismatch is flagged outright." |
| **Unsigned field** | ⚪ No Signature Found | "It catches the empty fields staff miss 15–20% of the time." |

Close on the value: **genuine signatures auto-approve in milliseconds;
everything suspicious is routed to a human — nothing slips through.**

---

## How it works

```
   submitted signature ─┐
                         ▼
   reference on file ──▶ preprocess (grayscale → Otsu → crop → resize/pad)
                         ▼
                         ink-density check ──(empty)──▶ No Signature Found
                         ▼
                         classical similarity score
                         ▼
                         decision vs per-doc-type threshold
```

### Scoring

`compute_classical_score()` blends three deterministic signals on the
normalized signatures — no training required:

```
final = 0.45 · SSIM(structural similarity)
      + 0.30 · shape match (Hu moments)
      + 0.25 · ink overlap (IoU)
```

The score is compared against a **per-document-type threshold** — stricter for
high-value documents:

| Document type       | Threshold |
|---------------------|-----------|
| `wire_transfer`     | 0.74      |
| `power_of_attorney` | 0.735     |
| `loan_agreement`    | 0.73      |
| `standard`          | 0.73      |
| `direct_debit`      | 0.72      |

### Decisions

| Decision            | When                                    |
|---------------------|-----------------------------------------|
| **Auto-Approved**   | score ≥ threshold                       |
| **Manual Review**   | 0.50 ≤ score < threshold                |
| **Fraud Flagged**   | score < 0.50 (gross mismatch)           |
| **No Signature Found** | signature field is empty (ink density ≈ 0) |

---

## Project layout

```
app/
  main.py          FastAPI app — demo UI + endpoints + Decision logic
  index.html       the demo web UI
  signatures.py    preprocess_signature, compute_ink_density,
                   compute_classical_score + thresholds
  make_samples.py  generates the demo sample signatures
  samples/         generated signature images
requirements.txt   6 demo dependencies
```

---

## Production roadmap (not in this codebase)

This repository is the **demo**. The production system extends it with:

1. **Deep-learning matching** — a trained **SigNet** Siamese CNN replaces
   classical scoring for higher accuracy and more confident fraud separation,
   fine-tuned on the client's own signatures. (Needs a GPU + signature data.)
2. **Signature-field detection** — **Azure AI Vision / Document Intelligence**
   locates every required signature field across full, multi-page documents.
3. **Cloud integration** — **Azure Blob Storage** for documents and reference
   signatures, plus an annotated side-by-side comparison view for the review
   queue.

The demo deliberately isolates the signature-comparison step so it runs
standalone and proves the approach with real, defensible numbers today.
