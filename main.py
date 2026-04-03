"""
FastAPI REST API for Customer Support Agent
Expose agent through HTTP endpoints
"""

from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Dict, Optional
import uvicorn
import json
from datetime import datetime
import sys
sys.path.append('.')
from agent_setup import CustomerSupportAgent

# ============================================================================
# PYDANTIC MODELS
# ============================================================================

class CustomerQuery(BaseModel):
    """Customer support query"""
    message: str
    customer_id: Optional[str] = None


class AgentResponse(BaseModel):
    """Agent response to customer"""
    response: str
    intent: str
    escalated: bool
    tools_used: List[str]
    confidence: float
    timestamp: str


class ConversationSummary(BaseModel):
    """Summary of conversation"""
    total_messages: int
    intents: List[str]
    escalated_count: int


class HealthStatus(BaseModel):
    """Health check response"""
    status: str
    agent_status: str
    timestamp: str


# ============================================================================
# FASTAPI APP
# ============================================================================

# Initialize FastAPI
app = FastAPI(
    title="Customer Support Agent API",
    description="Intelligent customer support agent with tools",
    version="1.0.0"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize agent
agent = CustomerSupportAgent(model_name="TinyLlama")


# ============================================================================
# ENDPOINTS
# ============================================================================

@app.get("/", tags=["Info"])
def root():
    """Root endpoint with API info"""
    return {
        "name": "Customer Support Agent API",
        "version": "1.0.0",
        "docs": "/docs",
        "redoc": "/redoc",
        "endpoints": {
            "POST /query": "Send customer query to agent",
            "GET /health": "Health check",
            "GET /summary": "Get conversation summary",
            "POST /test": "Run test queries"
        }
    }


@app.get("/health", response_model=HealthStatus, tags=["Health"])
def health_check():
    """Check API and agent health"""
    return {
        "status": "healthy",
        "agent_status": "ready",
        "timestamp": datetime.now().isoformat()
    }


@app.post("/query", response_model=AgentResponse, tags=["Agent"])
def process_query(query: CustomerQuery):
    """
    Process customer query through agent
    
    Example:
    ```
    {
        "message": "Where is my order?",
        "customer_id": "CUST123"
    }
    ```
    """
    try:
        if not query.message or len(query.message.strip()) == 0:
            raise HTTPException(status_code=400, detail="Message cannot be empty")
        
        # Process query
        response = agent.process_customer_query(query.message)
        
        return {
            "response": response["response"],
            "intent": response["intent"],
            "escalated": response["escalated"],
            "tools_used": response["tools_used"],
            "confidence": response["confidence"],
            "timestamp": response["timestamp"]
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.get("/summary", response_model=ConversationSummary, tags=["Agent"])
def get_summary():
    """Get summary of all conversations"""
    try:
        summary = agent.get_conversation_summary()
        
        # Count escalations
        escalated_count = sum(1 for msg in summary["conversation"] 
                            if msg.get("response", {}).get("escalated", False))
        
        return {
            "total_messages": summary["total_messages"],
            "intents": list(set(summary["intents"])),
            "escalated_count": escalated_count
        }
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@app.post("/test", tags=["Testing"])
def run_tests():
    """Run test queries to verify agent"""
    test_queries = [
        "Where is my order ORD123456?",
        "I want to return my item",
        "I was charged twice!",
        "Product arrived damaged",
        "Can't log into account"
    ]
    
    results = []
    for query_text in test_queries:
        response = agent.process_customer_query(query_text)
        results.append({
            "query": query_text,
            "intent": response["intent"],
            "escalated": response["escalated"],
            "tools_used": response["tools_used"]
        })
    
    return {
        "test_status": "completed",
        "queries_tested": len(results),
        "results": results,
        "timestamp": datetime.now().isoformat()
    }


@app.post("/reset", tags=["Agent"])
def reset_agent():
    """Reset agent conversation history"""
    agent.conversation_history = []
    return {
        "status": "reset",
        "message": "Conversation history cleared",
        "timestamp": datetime.now().isoformat()
    }


# ============================================================================
# ERROR HANDLERS
# ============================================================================

@app.exception_handler(HTTPException)
async def http_exception_handler(request, exc):
    """Handle HTTP exceptions"""
    return {
        "error": str(exc.detail),
        "status_code": exc.status_code,
        "timestamp": datetime.now().isoformat()
    }


# ============================================================================
# MAIN
# ============================================================================

if __name__ == "__main__":
    print("="*70)
    print("Starting Customer Support Agent API")
    print("="*70)
    print("\n📍 API running at: http://localhost:8000")
    print("📖 Documentation at: http://localhost:8000/docs\n")
    
    # Run server
    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        log_level="info"
    )
