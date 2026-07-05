import os
from typing_extensions import TypedDict
from google import genai
from google.genai import types

# Initialize the Gemini Engine
# api_key = os.environ.get("AQ.Ab8R
# Hardcode your token string explicitly into the argument field
# ai_client = genai.Client(api_key="AQ.Ab8RN6Lf8Q-LjiioSMKmOZCL1pu3GcywjTGYiiOO3RvjIaCimA")
api_key = os.environ.get("GEMINI_API_KEY")
ai_client = genai.Client(api_key=api_key)

# Define the central single source of truth passed across nodes
class AgentState(TypedDict):
    user_query: str
    retrieved_context: str
    diagnosis: str
    validation_score: int
    validation_feedback: str

# Node 1: The Retrieval Assistant
def document_retrieval_node(state: AgentState, vector_db) -> dict:
    print("[Agent 1: Retrieval] Extracting semantic contexts from FAISS...")
    context = vector_db.retrieve_context(state["user_query"])
    return {"retrieved_context": context}

# Node 2: The Core Reasoning Specialist
def architecture_reasoning_node(state: AgentState) -> dict:
    print("[Agent 2: Reasoning] Computing engineering logic options...")
    prompt = f"""You are an elite SRE System Engineer. Resolve the query using the provided architecture context.
    If the context doesn't contain the answer, use your deep technical knowledge to output a valid command execution path.
    
    Context: {state['retrieved_context']}
    Query: {state['user_query']}
    """
    response = ai_client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.2)
    )
    return {"diagnosis": response.text}

# Node 3: The Production Quality Auditor
def production_validation_node(state: AgentState) -> dict:
    print("[Agent 3: Validation] Verifying safety benchmarks...")
    prompt = f"""You are a production code reviewer. Grade this SRE response from 1 to 5.
    A score of 5 means the answer explicitly aligns with organizational directives and contains actionable terminal syntax.
    
    Response: {state['diagnosis']}
    
    Format your output strictly as:
    SCORE: <int>
    FEEDBACK: <text>
    """
    response = ai_client.models.generate_content(
        model='gemini-2.5-flash',
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.0)
    )
    
    # Secure string slicing to parse performance scores cleanly
    text = response.text
    try:
        score_line = [line for line in text.split("\n") if "SCORE:" in line][0]
        feedback_line = [line for line in text.split("\n") if "FEEDBACK:" in line][0]
        score = int(score_line.replace("SCORE:", "").strip())
        feedback = feedback_line.replace("FEEDBACK:", "").strip()
    except Exception:
        score = 3
        feedback = "Response evaluated but parsing context was brittle."
        
    return {"validation_score": score, "validation_feedback": feedback}
