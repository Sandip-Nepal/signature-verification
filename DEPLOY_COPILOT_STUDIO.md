# Deploy the Signature Verification API → use it in Copilot Studio

This guides deploying the FastAPI app to **Azure App Service (Linux/Python)** and
calling it from **Copilot Studio via an HTTP request node**.

---

## 0. What Copilot Studio will call

A JSON endpoint was added for this integration (multipart file upload is awkward
in Copilot Studio, so we use base64 instead):

```
POST  https://<your-app>.azurewebsites.net/api/verify-json
Content-Type: application/json

{
  "image_base64": "<base64 of the signature image to verify>",
  "customer_id": "alice",          // reference on file; OR use reference_base64
  "doc_type": "wire_transfer"      // optional, default "standard"
}
```

Response (200):

```json
{
  "present": true,
  "decision": "auto_approve",          // auto_approve | hard_review | fraud_flag
  "decision_label": "Auto-Approved",
  "final_score": 0.8012,
  "threshold": 0.74,
  "metrics": { "Structural similarity (SSIM)": 0.6989, "Shape match": 0.934, "Ink overlap": 0.8257 },
  "customer": "Alice Chen",
  "processing_ms": 18
}
```

> To compare against an arbitrary reference (not a bundled demo customer), send
> `reference_base64` instead of `customer_id`.

Health check: `GET /health` → `{"status":"ok"}`

---

## 1. Deploy to Azure App Service

Prereqs: [Azure CLI](https://learn.microsoft.com/cli/azure/) installed, and an
Azure subscription. Run from the project root (`d:\Unify\banking\signature-verification`).

```bash
az login

# Variables — change names to something unique for the web app.
RG=rg-wiredesk-sigverify
LOC=eastus
APP=wiredesk-sigverify        # must be globally unique -> becomes <APP>.azurewebsites.net

az group create -n $RG -l $LOC

# Create + deploy in one step (zips the current folder, builds on the server).
az webapp up \
  --name $APP \
  --resource-group $RG \
  --location $LOC \
  --runtime "PYTHON:3.11" \
  --sku B1

# Tell App Service how to start the ASGI app.
az webapp config set \
  --name $APP --resource-group $RG \
  --startup-file "gunicorn app.main:app --worker-class uvicorn.workers.UvicornWorker --workers 2 --timeout 120"
```

`az webapp up` uses Oryx to `pip install -r requirements.txt` on the server, so
`opencv-python-headless` and `scikit-image` build correctly on Linux.

**Verify it's live:**

```bash
curl https://$APP.azurewebsites.net/health
# {"status":"ok"}
```

Open `https://<APP>.azurewebsites.net/docs` for the interactive Swagger UI, or
`/` for the demo screen.

> First cold start after deploy can take 30–60s while the image stack loads.

---

## 2. Call it from Copilot Studio (HTTP request node)

In your agent/topic, add an action → **Send an HTTP request** (Power Automate /
Copilot Studio HTTP connector):

| Field | Value |
|-------|-------|
| **Method** | `POST` |
| **URL** | `https://<APP>.azurewebsites.net/api/verify-json` |
| **Headers** | `Content-Type: application/json` |
| **Body** | see below |

**Body** (wire the values to your topic variables):

```json
{
  "image_base64": "@{variables.SignatureBase64}",
  "customer_id": "@{variables.CustomerId}",
  "doc_type": "@{variables.DocType}"
}
```

**Parse the response** — set the response type to JSON with this sample schema so
downstream nodes can read the fields:

```json
{
  "type": "object",
  "properties": {
    "present": { "type": "boolean" },
    "decision": { "type": "string" },
    "decision_label": { "type": "string" },
    "final_score": { "type": "number" },
    "threshold": { "type": "number" },
    "blurb": { "type": "string" }
  }
}
```

Then branch on `decision`:
- `auto_approve` → proceed
- `hard_review` → route to a human reviewer
- `fraud_flag` → block / escalate

### Getting the image into `image_base64`
- If a user uploads a file in the conversation, get its content and base64-encode
  it (Power Automate: `base64(...)` on the file content).
- The string may include a `data:image/png;base64,` prefix — the API strips it.

---

## 3. Notes & hardening (before real use)

- **Auth**: the endpoint is currently open. For anything beyond a demo, add an API
  key header check or put it behind Azure API Management / App Service auth, then
  add that header in the Copilot Studio HTTP node.
- **Demo references**: `customer_id` only knows the bundled samples (`alice`,
  `robert`). Real deployments should pass `reference_base64` (the customer's
  signature on file) or wire the engine to a signature store.
- **Scoring** is classical CV (SSIM + Hu-moment shape + ink overlap), deterministic
  and offline — no model/Azure dependency. Thresholds are demo-calibrated in
  `app/signatures.py`.
