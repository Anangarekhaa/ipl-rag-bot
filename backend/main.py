import sys
import os
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), '.')))

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from langgraph.graph import StateGraph, END

from backend.agents.state import IPLBotState
from backend.agents.intent_router import intent_router_node
from backend.agents.sql_agent import sql_agent_node
from backend.agents.vector_agent import vector_agent_node
from backend.agents.web_agent import web_agent_node
from backend.agents.response_agent import response_agent_node

app = FastAPI()

                 
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"] ,                            
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

                        
def create_graph():
    workflow = StateGraph(IPLBotState)

                  
    workflow.add_node("intent_router", intent_router_node)
    workflow.add_node("sql_agent", sql_agent_node)
    workflow.add_node("vector_agent", vector_agent_node)
    workflow.add_node("web_agent", web_agent_node)
    workflow.add_node("response_agent", response_agent_node)
                                      
    workflow.add_edge("intent_router", "sql_agent")
    workflow.add_edge("sql_agent", "vector_agent")                                 
    workflow.add_edge("vector_agent", "response_agent")                         

                                         
    workflow.add_conditional_edges(
        "intent_router",
        lambda state: state["intent"],
        {
            "sql": "sql_agent",
            "vector": "vector_agent",
            "web": "web_agent",
            "hybrid": "sql_agent"                                                                       
        }
    )
            
    workflow.set_entry_point("intent_router")               
    return workflow.compile()

                           
app_graph = create_graph()

class ChatRequest(BaseModel):
    message: str

class ChatResponse(BaseModel):
    response: str
    source: str
    confidence: str
    cached: bool

@app.post("/chat", response_model=ChatResponse)
async def chat_endpoint(request: ChatRequest):
    message = request.message
    initial_state: IPLBotState = {
        "query": message,
        "processed_query": "",
        "intent": "",
        "sql_result": None,
        "vector_result": None,
        "web_result": None,
        "confidence": "LOW",
        "final_answer": "",
        "source": "",
        "cached": False,
    }
    
    try:
        result_state = app_graph.invoke(initial_state)
        return ChatResponse(
            response=result_state["final_answer"],
            source=result_state["source"],
            confidence=result_state["confidence"],
            cached=result_state["cached"]
        )
    except Exception as e:
        print(f"Error during graph invocation: {e}")
        raise HTTPException(status_code=500, detail="Internal server error")

@app.get("/health")
def health_check():
    return {"status": "ok"}

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
