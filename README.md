# ICICI SolveX — Autonomous Death-Claim Intelligence

> **ICICI Prudential Life** · One upload → OCR, structured extraction, cross-document verification, face match, a 7-agent fraud engine, policy reasoning (RAG), an explainable decision, and a downloadable PDF report — fully automatic.

ICICI SolveX turns a folder of messy claim documents (PDFs, scans, photos) into a defensible, **explainable** settlement recommendation. A claims officer uploads the documents once; the backend runs the entire pipeline securely on Google Cloud, and the dashboard streams every stage live — ending in an IRDAI-style **Explainability Report (PDF)**.

---

## ✨ Key Features

- **End-to-End Automation** — Upload → OCR → Extraction → Validation → Cross-Doc Match → Face Verification → **Fraud** → **Policy** → Decision.
- **Serverless Cloud Architecture** — Fully deployed on Google Cloud Run with Firestore state locking to ensure scalability and fault tolerance.
- **Explainable Decisions** — Generates a downloadable, highly detailed PDF report (ReportLab) outlining the exact rationale behind every fraud and policy decision.
- **Cross-Document Verification** — Advanced field mapping, honorific-aware name matching, and masked-Aadhaar last-4 matching.
- **Graceful Degradation** — Missing API keys or failed dependencies (like Face Verification) never crash the pipeline; they surface as explicit, debuggable states.

---

## 🏗️ Architecture

The platform operates on a decoupled, asynchronous architecture where heavy machine learning workloads are isolated from fast, user-facing web requests.

- **Frontend:** React + Vite + Tailwind (Deployed on Vercel)
- **Backend:** FastAPI (Deployed on Google Cloud Run in `asia-south1`)
- **Database / State:** Google Cloud Firestore (Native Mode)
- **ML / AI Stack:** LangGraph, LangChain, FAISS, Gemini 2.5 Flash, HuggingFace, DeepFace, RapidOCR.

### Pipeline Execution Flow
1. **Intake (Sync):** FastAPI receives documents, runs OCR (RapidOCR/GCP Document AI), stores raw data in Firestore, and returns a fast `200 OK`.
2. **Fraud Intelligence (Async):** A background daemon triggers a 7-agent architecture (Data Normalization, Trust Analysis, External Verification, Early Claim Detection, Non-Disclosure, Conflict Resolution, Graph Analysis) and Face Verification.
3. **Policy Reasoning (Async):** LangGraph orchestrates a deterministic RAG workflow over ICICI iProtect Smart clauses using FAISS and Gemini 2.5 Flash to evaluate exclusions and compute final coverage.

---

## 🚀 Local Development Guide

**Prerequisites:** Python 3.12, Node 18+, Google Cloud CLI (`gcloud`).

### 1. Backend Setup

```bash
# Clone the repository
git clone https://github.com/Vinay7115/ICICI_SolveX.git
cd ICICI_SolveX

# Install dependencies (requires C++ build tools for FAISS/OpenCV)
pip install -r requirements-runtime.txt

# Set up environment variables
cp .env.example .env
```

**Crucial `.env` Variables for Local Dev:**
Ensure you populate your `.env` with your API keys and Google Cloud credentials:
- `GCP_PROJECT_ID=your-project-id`
- `GEMINI_API_KEY=your-gemini-key`
- `GOOGLE_APPLICATION_CREDENTIALS=/path/to/your/service-account.json` (Required for local Firestore access)

```bash
# Start the FastAPI backend
uvicorn api.main:app --port 8001 --reload
```
*API docs available at: `http://localhost:8001/docs`*

### 2. Frontend Setup

```bash
cd frontend
npm install
npm run dev
```
*Dashboard available at: `http://localhost:3000`*

---

## ☁️ Google Cloud Run Deployment

The backend relies on heavy C-extensions (FAISS, gRPC, OpenCV). To avoid Out-Of-Memory (OOM) crashes and CPU throttling during background thread execution, use the following deployment configuration:

```bash
# 1. Ensure your Google Cloud Project is set
gcloud config set project your-project-id

# 2. Deploy to Cloud Run (Minimum 4Gi Memory is strictly required)
gcloud run deploy claimos-backend \
  --source . \
  --region asia-south1 \
  --memory 4Gi \
  --cpu 2 \
  --min-instances 1 \
  --max-instances 10 \
  --env-vars-file cloud_run_env.yaml
```

**IAM Requirements:**
The default Cloud Run service account MUST have the **Cloud Datastore User** (`roles/datastore.user`) role to write batch states to Firestore.
```bash
gcloud projects add-iam-policy-binding your-project-id \
    --member="serviceAccount:YOUR_PROJECT_NUMBER-compute@developer.gserviceaccount.com" \
    --role="roles/datastore.user"
```

---

## 🔌 Core Technologies

- **Backend:** FastAPI, Python 3.12, Uvicorn.
- **AI/ML:** LangGraph, LangChain, Google GenAI (Gemini 2.5), HuggingFace (`BAAI/bge-small-en-v1.5`), FAISS, DeepFace.
- **OCR:** RapidOCR (ONNX), PyTesseract, GCP Document AI.
- **Infrastructure:** Google Cloud Run, Google Cloud Firestore, Docker.
- **Frontend:** React 18, Vite, TailwindCSS, Recharts, Radix UI.
