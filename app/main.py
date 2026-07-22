"""WireDesk Signature Verification — interactive demo.

Offline demo for stakeholder / client presentations. Runs the real signature
engine with classical scoring — no Azure, no internet, no trained model — so
every score is genuine.

Endpoints:
  GET  /                interactive demo UI
  GET  /api/config      dropdown + scenario config
  POST /api/verify      verify a submitted signature against the one on file
  GET  /samples/{name}  demo sample images

Run:  uvicorn app.main:app --port 8000   →   http://localhost:8000
"""

import base64
import binascii
import os
import time
from enum import Enum

import cv2
import numpy as np
from fastapi import FastAPI, Form, File, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse, FileResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from app.signatures import (
    preprocess_signature,
    compute_ink_density,
    compute_classical_score,
    CLASSICAL_THRESHOLDS,
)

BASE = os.path.dirname(__file__)
SAMPLES_DIR = os.path.join(BASE, "samples")

app = FastAPI(title="WireDesk Signature Verification")

# Copilot Studio / Power Platform call server-to-server, but CORS is harmless
# here and keeps browser-based test tools working.
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


class Decision(Enum):
    AUTO_APPROVE = "auto_approve"
    HARD_REVIEW  = "hard_review"    # doesn't confidently match → human review
    FRAUD_FLAG   = "fraud_flag"     # gross mismatch → likely forgery/wrong signer


CUSTOMERS = [
    {"id": "alice", "name": "Alice Chen", "account": "•••• 4821"},
    {"id": "robert", "name": "Robert Mensah", "account": "•••• 7390"},
]
DOC_TYPES = [
    {"id": "wire_transfer", "label": "Wire Transfer Authorization"},
    {"id": "power_of_attorney", "label": "Power of Attorney"},
    {"id": "loan_agreement", "label": "Loan Agreement"},
    {"id": "direct_debit", "label": "Direct Debit Mandate"},
    {"id": "standard", "label": "Standard Document"},
]
SCENARIOS = [
    {"id": "genuine", "label": "Genuine signature", "hint": "customer signs again"},
    {"id": "forgery", "label": "Forgery attempt", "hint": "someone imitates it"},
    {"id": "other", "label": "Wrong customer", "hint": "a different person's signature"},
    {"id": "mismatch", "label": "Blatant mismatch", "hint": "a crude, unrelated mark"},
    {"id": "unsigned", "label": "Unsigned field", "hint": "left blank"},
]
DECISION_META = {
    Decision.AUTO_APPROVE: {"label": "Auto-Approved", "tone": "approve",
                            "blurb": "Signature matches the reference on file."},
    Decision.HARD_REVIEW:  {"label": "Manual Review", "tone": "review",
                            "blurb": "Does not confidently match — route to a reviewer."},
    Decision.FRAUD_FLAG:   {"label": "Fraud Flagged", "tone": "fraud",
                            "blurb": "Strong mismatch — likely forgery or wrong signer."},
}


def _resolve_sample(customer_id: str, scenario: str) -> str:
    if scenario == "genuine":
        return f"{customer_id}_genuine.png"
    if scenario == "forgery":
        return f"{customer_id}_forgery.png"
    if scenario == "unsigned":
        return "unsigned.png"
    if scenario == "mismatch":
        return "mismatch.png"
    if scenario == "other":
        other = "robert" if customer_id == "alice" else "alice"
        return f"{other}_genuine.png"
    raise ValueError(f"unknown scenario {scenario!r}")


def _load_gray(path: str) -> np.ndarray:
    img = cv2.imread(path, cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError(f"could not read {path}")
    return img


def _data_url(gray: np.ndarray) -> str:
    _, buf = cv2.imencode(".png", gray)
    return "data:image/png;base64," + base64.b64encode(buf.tobytes()).decode()


def _classify(score: float, threshold: float) -> Decision:
    """Map a classical similarity score to a decision (demo-calibrated bands)."""
    if score >= threshold:
        return Decision.AUTO_APPROVE
    if score < 0.50:              # gross mismatch — nothing like the reference
        return Decision.FRAUD_FLAG
    return Decision.HARD_REVIEW   # doesn't confidently match → human review


def _decode_b64_image(b64: str) -> np.ndarray:
    """Decode a base64 (optionally data-URL) string into a grayscale image."""
    b64 = b64.strip()
    if b64.startswith("data:") and "," in b64:
        b64 = b64.split(",", 1)[1]
    try:
        raw = base64.b64decode(b64, validate=True)
    except (binascii.Error, ValueError) as exc:
        raise ValueError("image is not valid base64") from exc
    img = cv2.imdecode(np.frombuffer(raw, np.uint8), cv2.IMREAD_GRAYSCALE)
    if img is None:
        raise ValueError("base64 did not decode to a readable image")
    return img


def _score_verification(ref_img: np.ndarray, submitted: np.ndarray, doc_type: str) -> dict:
    """Core verification: compare a submitted signature to a reference image.

    Returns the decision block shared by the form and JSON endpoints. Assumes
    both inputs are grayscale image arrays.
    """
    threshold = CLASSICAL_THRESHOLDS.get(doc_type, 0.73)
    ink = compute_ink_density(submitted)

    if ink < 0.005:      # nothing was signed
        return {
            "present": False,
            "decision": Decision.HARD_REVIEW.value,
            "decision_label": "No Signature Found",
            "tone": "missing",
            "blurb": "The signature field is empty — the document is incomplete.",
            "final_score": None, "threshold": threshold, "metrics": None,
        }

    ref_p = preprocess_signature(ref_img)
    sub_p = preprocess_signature(submitted)
    result = compute_classical_score(sub_p, ref_p, doc_type)
    decision = _classify(result["final_score"], threshold)
    meta = DECISION_META[decision]
    return {
        "present": True,
        "decision": decision.value,
        "decision_label": meta["label"],
        "tone": meta["tone"],
        "blurb": meta["blurb"],
        "final_score": result["final_score"],
        "threshold": threshold,
        "metrics": {
            "Structural similarity (SSIM)": result["ssim_score"],
            "Shape match": result["shape_sim"],
            "Ink overlap": result["overlap"],
        },
    }


@app.get("/api/config")
async def config():
    doc_types = [{**d, "threshold": CLASSICAL_THRESHOLDS.get(d["id"], 0.73)}
                 for d in DOC_TYPES]
    return {"customers": CUSTOMERS, "doc_types": doc_types, "scenarios": SCENARIOS}


@app.get("/samples/{name}")
async def sample(name: str):
    path = os.path.join(SAMPLES_DIR, os.path.basename(name))
    if not os.path.exists(path):
        return JSONResponse({"error": "not found"}, status_code=404)
    return FileResponse(path, media_type="image/png")


@app.post("/api/verify")
async def verify_demo(
    customer_id: str = Form(...),
    doc_type: str = Form("standard"),
    scenario: str = Form("genuine"),
    file: UploadFile | None = File(None),
):
    start = time.perf_counter()
    customer = next((c for c in CUSTOMERS if c["id"] == customer_id), None)
    if customer is None:
        return JSONResponse({"error": "unknown customer"}, status_code=400)

    ref_img = _load_gray(os.path.join(SAMPLES_DIR, f"{customer_id}_reference.png"))

    # An uploaded file wins; otherwise use the chosen scenario's sample.
    if file is not None:
        data = await file.read()
        submitted = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_GRAYSCALE)
        scenario_used = "upload"
        if submitted is None:
            return JSONResponse({"error": "could not read uploaded image"}, status_code=400)
    else:
        submitted = _load_gray(os.path.join(SAMPLES_DIR, _resolve_sample(customer_id, scenario)))
        scenario_used = scenario

    resp = _score_verification(ref_img, submitted, doc_type)

    resp.update({
        "customer": customer["name"],
        "account": customer["account"],
        "doc_type": doc_type,
        "scenario": scenario_used,
        "reference_img": _data_url(ref_img),
        "submitted_img": _data_url(submitted),
        "processing_ms": int((time.perf_counter() - start) * 1000),
    })
    return resp


class VerifyJSONRequest(BaseModel):
    """JSON body for the Copilot Studio / integration endpoint.

    Provide the signature to check as `image_base64`. The reference to compare
    against comes from either an on-file customer (`customer_id`) or an explicit
    `reference_base64`.
    """
    image_base64: str
    customer_id: str | None = None
    reference_base64: str | None = None
    doc_type: str = "standard"


@app.post("/api/verify-json")
async def verify_json(req: VerifyJSONRequest):
    """Verify a base64-encoded signature. Designed for Copilot Studio HTTP calls."""
    start = time.perf_counter()

    # Resolve the reference signature: explicit image wins, else on-file customer.
    customer_name = account = None
    if req.reference_base64:
        try:
            ref_img = _decode_b64_image(req.reference_base64)
        except ValueError as exc:
            return JSONResponse({"error": f"reference_base64: {exc}"}, status_code=400)
    elif req.customer_id:
        customer = next((c for c in CUSTOMERS if c["id"] == req.customer_id), None)
        if customer is None:
            return JSONResponse({"error": "unknown customer_id"}, status_code=400)
        ref_img = _load_gray(os.path.join(SAMPLES_DIR, f"{req.customer_id}_reference.png"))
        customer_name, account = customer["name"], customer["account"]
    else:
        return JSONResponse(
            {"error": "provide either customer_id or reference_base64"},
            status_code=400,
        )

    try:
        submitted = _decode_b64_image(req.image_base64)
    except ValueError as exc:
        return JSONResponse({"error": f"image_base64: {exc}"}, status_code=400)

    resp = _score_verification(ref_img, submitted, req.doc_type)
    resp.update({
        "customer": customer_name,
        "account": account,
        "doc_type": req.doc_type,
        "processing_ms": int((time.perf_counter() - start) * 1000),
    })
    return resp


@app.get("/health")
async def health():
    return {"status": "ok"}


_PAGE = open(os.path.join(BASE, "index.html"), encoding="utf-8").read()


@app.get("/", response_class=HTMLResponse)
async def index():
    return _PAGE
