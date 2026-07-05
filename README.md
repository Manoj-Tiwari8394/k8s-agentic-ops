# Enterprise Multi-Agent RAG & Telemetry Platform

A production-grade, asynchronous AI Platform that couples a local vector database knowledge system with a state-managed Multi-Agent LangGraph orchestration framework. The platform exposes a high-throughput FastAPI ingress layer and streams live model latency, system parameters, and evaluation metrics to a centralized MLflow Tracking infrastructure.

## 🏗️ Platform Architecture

The system treats AI tasks as a multi-stage software factory assembly pipeline:
1. **FastAPI Ingress Layer:** Captures raw JSON payload traffic hooks.
2. **FAISS Vector DB Node:** Executes a semantic localized search against enterprise data policies using `all-MiniLM-L6-v2` text embeddings.
3. **Reasoning Agent Node:** Synthesizes the extracted raw log context to construct detailed SRE diagnosis reports via Gemini.
4. **Validation Auditor Node:** Executes an automated LLM-as-a-Judge inspection block to grade actionability before data finalization.
5. **MLflow Telemetry Gateway:** Streams live metrics, performance parameters, and generated text markdowns straight to an external telemetry dashboard.

---

## 📊 Live System Telemetry (MLflow Monitoring)

### Experiment Execution Tracking Dashboard
Here we monitor real-time api inference performance, tracking token evaluation latencies and safety scores simultaneously:
![MLflow Run Tracking](assets/mlflow_dashboard.png)

### Persistent Artifact Management Storage
Every single response markdown document and log extraction context is preserved cleanly for compliance audits:
![MLflow Artifact Storage](assets/mlflow_artifacts.png)

---

## 🚀 Step-by-Step Installation & Local Quickstart

### 1. Initialize Your Environment Path
Ensure your Python virtual environment pathing limits are explicitly added to your terminal session:
```bash
source .k8s-env/bin/activate
export PYTHONPATH=$PYTHONPATH:$(pwd)


2. Boot Your Telemetry Store Instance

mlflow server --backend-store-uri sqlite:///mlflow.db --default-artifact-root ./mlartifacts --host 127.0.0.1 --port 5000


3. Launch the FastAPI Microservice Engine

python3 app/main.py


4. Fire the Pipeline Test Harness Packet

python3 test_pipeline.py



🛠️ Production Stack Architecture

API Frame: FastAPI & Uvicorn

Orchestration Workflow Engine: LangGraph (Stateful Data Graphs)

Vector Index Engine: FAISS (Facebook AI Similarity Search)

Embedding Transformer: Sentence-Transformers (all-MiniLM-L6-v2)

Telemetry System Monitor: MLflow Enterprise tracking suite
