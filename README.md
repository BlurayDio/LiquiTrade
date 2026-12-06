# LiquiTrade — AI-Gated MSME Invoice Tokenization on NPCI Drunix

**LiquiTrade** is an enterprise-grade, permissioned trade-finance and working-capital protocol built on **NPCI Drunix** (a high-throughput fork of Hyperledger Fabric v2.5.x). It enables Indian MSMEs to convert verified GST e-invoices into fractional **₹100 receivable tokens**, unlocking instant working capital via **UPI / UMI rails** while enforcing pre-mint AI fraud screening, multi-org buyer endorsements, and NPCI regulator identity governance.

---

## Core Architecture & Security Pillars

1. **Multi-Organization Permissioned Ledger (`mychannel` · `liquitrade:1.0`)**
   * Runs on **NPCI Drunix** with segregated peer responsibilities, stateless transaction validation, and SQL-backed on-chain state across four distinct stakeholder MSPs:
     * **`Org1MSP`** — MSME Sellers
     * **`Org2MSP`** — Anchor Corporate Buyers
     * **`InvestorMSP`** — Retail Investors & Institutional Liquidity Providers
     * **`AdminMSP`** — NPCI / UMI Network Regulators
2. **Pre-Mint AI Risk Gatekeeper (`:8000`)**
   * **Hardened Document Ingestion (`/ocr-extract`):** Extracts invoice data from `.pdf`, `.docx`, `.png`, `.jpg`, and `.txt` files via `python-docx`, `PdfReader`, and `Tesseract OCR`. Enforces word-level OCR confidence and alphanumeric coherence gates (rejecting blurry or illegible scans) alongside active XSS, SQL, shell, and LLM prompt-injection filtering—with **zero synthetic regex fallbacks**.
   * **Multi-Layer Fraud & Credit Engine (`/evaluate`):**
     * **Velocity Scoring:** Compares invoice value against the MSME's 6-month historical baseline (`<= +25%` → `TIER_A` eligible for 20% institutional LP auto-buy; `+25% to +100%` → `TIER_B`; `> +100%` spike → `QUARANTINED`).
     * **Double-Financing & Graph Cycle Detection:** Blocks duplicate SHA-256 invoice/IRN hashes (`SEEN_HASHES`), identical Seller/Buyer GSTINs (self-invoicing), and circular trading loops via `networkx` directed graph traversal.
     * **Statistical Anomaly Detection:** Evaluates invoice amount, tenor, GST rate, and round-number patterns with `IsolationForest`.
   * **Cryptographic Attestation:** Signs cleared receivables with an **ECDSA P-256** keypair before the gateway submits them to chaincode.
3. **NPCI Regulator Identity Governance & UMI DvP Settlement (`:8080`)**
   * **Custom Wallet Approval Gate:** Any custom `drunix1...` wallet identity is held in a `PENDING` state upon registration and blocked from accessing stakeholder portals until **`NPCI-ADMIN-01`** explicitly approves it in the Admin Console.
   * **UMI / UBC Delivery-versus-Payment (DvP):** Settles matured receivables pro-rata across fractional token holders and exports standardized `inter_ledger` (`SI13` + `SILT`) UMI settlement JSON payloads.

---

## Repository Structure

```text
LiquiTrade/
├── chaincode/                 # Go smart contract (liquitrade:1.0) for Drunix / Fabric
├── network/                   # Drunix multi-org Docker & channel bootstrap scripts
└── liquitrade/
    ├── ai-gatekeeper/         # FastAPI AI Risk Gatekeeper (:8000) — OCR, LLM & ECDSA signer
    │   ├── main.py
    │   └── requirements.txt
    └── gateway/               # FastAPI UMI Gateway & Web UI (:8080)
        ├── app.py
        └── static/
            ├── login.html     # Unified MSP gateway & custom wallet approval hold
            ├── msme.html      # MSME invoice upload, AI risk gate & minting portal
            ├── buyer.html     # Anchor corporate buyer payable endorsement portal
            ├── investor.html  # Fractional ₹100 receivable marketplace & UPI checkout
            └── admin.html     # NPCI regulator console, wallet approvals & UMI DvP export
```

---

## Prerequisites

* **OS:** Ubuntu 22.04 / 24.04 LTS (native Linux or WSL2)
* **Runtime & Tools:** Python `3.11+`, Docker & Docker Compose, Go `1.21+`, `jq`, `curl`
* **System OCR Libraries:** `tesseract-ocr` and `poppler-utils`
* **AI Extraction Backend (choose one):**
  * **Local:** [Ollama](https://ollama.com/) running `qwen3:8b` (`ollama pull qwen3:8b`)
  * **Cloud:** API key for Groq, OpenAI, Gemini, or OpenRouter (configurable directly in the web UI header)

---

## Step-by-Step Setup & Run Guide

### 1. Clone the Repository & Install System Dependencies
```bash
git clone [https://github.com/](https://github.com/)<your-username>/LiquiTrade.git
cd LiquiTrade

sudo apt-get update
sudo apt-get install -y python3-venv python3-pip tesseract-ocr poppler-utils jq curl
```

### 2. Start the NPCI Drunix Blockchain Network & Deploy Chaincode
*(If running with the full Drunix multi-org Docker network; skip to Step 3 if running in standalone gateway simulation mode.)*
```bash
cd network
./network.sh up createChannel -c mychannel
./network.sh deployCC -ccn liquitrade -ccp ../chaincode -ccl go
cd ..
```

### 3. Set Up the Python Virtual Environment
```bash
python3 -m venv liquitrade/ai-gatekeeper/.venv
source liquitrade/ai-gatekeeper/.venv/bin/activate

pip install --upgrade pip
pip install -r liquitrade/ai-gatekeeper/requirements.txt
pip install python-docx fastapi uvicorn python-multipart pypdf pillow pytesseract scikit-learn networkx cryptography
```

### 4. Start Both Backend Services
Start the **AI Gatekeeper (`:8000`)** and the **UMI Gateway (`:8080`)**:

```bash
source liquitrade/ai-gatekeeper/.venv/bin/activate
pkill -f uvicorn 2>/dev/null || true

# 1. Start AI Risk Gatekeeper on port 8000
nohup uvicorn main:app --app-dir liquitrade/ai-gatekeeper \
    --host 0.0.0.0 --port 8000 > /tmp/ai_gatekeeper.log 2>&1 &

# 2. Start UMI Gateway & Web UI on port 8080
nohup uvicorn liquitrade.gateway.app:app \
    --host 0.0.0.0 --port 8080 > /tmp/gateway.log 2>&1 &

sleep 2
curl -s [http://127.0.0.1:8000/docs](http://127.0.0.1:8000/docs) > /dev/null && echo "[OK] AI Gatekeeper active on :8000"
curl -I -s [http://127.0.0.1:8080/login.html](http://127.0.0.1:8080/login.html) | head -n 1
```

---

## End-to-End Walkthrough & Demo Credentials

Open **`http://127.0.0.1:8080/login.html`** in your browser. All built-in demo identities use password **`demo1234`**:

| Step | Portal | Participant ID | MSP Org | Action |
| :--- | :--- | :--- | :--- | :--- |
| **1** | `msme.html` | `MSME-TN-01` | `Org1MSP` | Upload a GST invoice (`.pdf`, `.docx`, `.png`, `.jpg`, `.txt`), run OCR + AI Risk Gatekeeper, and mint cleared receivables on Drunix. |
| **2** | `buyer.html` | `BUYER-CORP-01` | `Org2MSP` | Inspect incoming payables addressed to your GSTIN and cryptographically endorse them on-chain. |
| **3** | `investor.html` | `INVESTOR-RETAIL-01` / `INSTITUTION_LP_DEFAULT` | `InvestorMSP` | Purchase fractional **₹100 receivable tokens** over simulated NPCI UPI rails. |
| **4** | `admin.html` | `NPCI-ADMIN-01` | `AdminMSP` | Approve/reject custom `drunix1...` wallet registrations, audit quarantined fraud alerts, trigger maturity settlement, and export **UMI DvP JSON** payloads. |
