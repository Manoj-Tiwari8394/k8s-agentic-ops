import os
import time
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import mlflow
from app.vector_db import LocalVectorDB
from app.agents import (
    AgentState, 
    document_retrieval_node, 
    architecture_reasoning_node, 
    production_validation_node
)

# 1. Coordinate External Orchestration Infrastructure
mlflow.set_tracking_uri("http://127.0.0.1:5000")
mlflow.set_experiment("Production_RAG_Agent_Platform")

app = FastAPI(title="Enterprise Agentic AI Ingress Platform")

# Instantiate our local data vectors on startup
DOC_PATH = os.path.abspath("data/architecture_doc.txt")
vdb = LocalVectorDB(DOC_PATH)

class QueryRequest(BaseModel):
    query: str

class QueryResponse(BaseModel):
    status: str
    context_found: str
    remediation: str
    security_score: int
    feedback: str
    latency_ms: float

@app.post("/api/v1/agent/solve", response_model=QueryResponse)
def run_agent_pipeline(payload: QueryRequest):
    start_time = time.time()
    
    # 2. Open an Isolated Tracking Run Session with MLflow
    with mlflow.start_run(run_name="live_api_inference_event"):
        mlflow.log_param("user_raw_query", payload.query)
        
        # 3. Initialize Shared State Object Configuration
        state: AgentState = {
            "user_query": payload.query,
            "retrieved_context": "",
            "diagnosis": "",
            "validation_score": 0,
            "validation_feedback": ""
        }
        
        try:
            # 4. Sequential Framework Pipeline Coordination Loop
            state.update(document_retrieval_node(state, vdb))
            state.update(architecture_reasoning_node(state))
            state.update(production_validation_node(state))
            
            compute_latency = (time.time() - start_time) * 1000
            
            # 5. Broadcast Internal Telemetry Metrics out to Central Server
            mlflow.log_metric("inference_latency_ms", compute_latency)
            mlflow.log_metric("validation_guard_score", state["validation_score"])
            mlflow.log_text(state["diagnosis"], "agent_response.md")
            
            return QueryResponse(
                status="Success",
                context_found=state["retrieved_context"],
                remediation=state["diagnosis"],
                security_score=state["validation_score"],
                feedback=state["validation_feedback"],
                latency_ms=round(compute_latency, 2)
            )
            
        except Exception as e:
            mlflow.log_param("execution_status", "Failed")
            mlflow.set_tag("error_reason", str(e))
            raise HTTPException(status_code=500, detail=f"Internal Core Processing Failure: {str(e)}")

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=8000)
