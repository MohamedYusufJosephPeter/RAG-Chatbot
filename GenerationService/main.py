from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import httpx
import logging
import json

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Generation Service", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Ollama configuration
OLLAMA_BASE_URL = "http://localhost:11434"
DEFAULT_MODEL = "llama3"

# Pydantic models
class GenerateRequest(BaseModel):
    question: str
    context: List[dict]
    model: str = DEFAULT_MODEL
    max_tokens: Optional[int] = 512
    temperature: Optional[float] = 0.7

class GenerateResponse(BaseModel):
    answer: str
    model_used: str
    tokens_used: Optional[int] = None

class ModelInfo(BaseModel):
    name: str
    size: str
    modified_at: str
    digest: str

def format_context_for_llm(context_chunks: List[dict]) -> str:
    """Format context chunks for LLM input"""
    formatted_context = "Relevant information from the document:\n\n"
    
    for i, chunk in enumerate(context_chunks, 1):
        formatted_context += f"Source {i}:\n{chunk['content']}\n\n"
    
    return formatted_context.strip()

def create_rag_prompt(question: str, context: str) -> str:
    """Create a RAG prompt for the LLM"""
    prompt = f"""You are a helpful assistant that answers questions based on the provided context. 
Use only the information from the context to answer the question. If the context doesn't contain enough information to answer the question, say so.

Context:
{context}

Question: {question}

Answer:"""
    return prompt

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    try:
        # Check if Ollama is running
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=5.0)
            if response.status_code == 200:
                return {"status": "healthy", "service": "generation_service", "ollama": "connected"}
            else:
                return {"status": "degraded", "service": "generation_service", "ollama": "disconnected"}
    except Exception as e:
        return {"status": "unhealthy", "service": "generation_service", "ollama": "disconnected", "error": str(e)}

@app.get("/models", response_model=List[ModelInfo])
async def list_models():
    """List available Ollama models"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get(f"{OLLAMA_BASE_URL}/api/tags", timeout=10.0)
            
            if response.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to connect to Ollama")
            
            data = response.json()
            models = []
            
            for model in data.get("models", []):
                models.append(ModelInfo(
                    name=model["name"],
                    size=model.get("size", "Unknown"),
                    modified_at=model.get("modified_at", "Unknown"),
                    digest=model.get("digest", "Unknown")
                ))
            
            return models
            
    except Exception as e:
        logger.error(f"Error listing models: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error listing models: {str(e)}")

@app.post("/generate", response_model=GenerateResponse)
async def generate_answer(request: GenerateRequest):
    """Generate an answer using Ollama with RAG context"""
    try:
        # Format context for the LLM
        context_text = format_context_for_llm(request.context)
        
        # Create RAG prompt
        prompt = create_rag_prompt(request.question, context_text)
        
        # Prepare request for Ollama
        ollama_request = {
            "model": request.model,
            "prompt": prompt,
            "stream": False,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens
            }
        }
        
        # Call Ollama API
        async with httpx.AsyncClient(timeout=120.0) as client:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/generate",
                json=ollama_request
            )
            
            if response.status_code != 200:
                error_text = response.text
                logger.error(f"Ollama API error: {error_text}")
                raise HTTPException(
                    status_code=500, 
                    detail=f"Ollama API error: {error_text}"
                )
            
            result = response.json()
            
            # Extract answer from response
            answer = result.get("response", "").strip()
            
            if not answer:
                answer = "I apologize, but I couldn't generate a response. Please try again."
            
            return GenerateResponse(
                answer=answer,
                model_used=request.model,
                tokens_used=result.get("eval_count", 0)
            )
            
    except httpx.TimeoutException:
        logger.error("Timeout while calling Ollama API")
        raise HTTPException(status_code=504, detail="Request timeout - Ollama took too long to respond")
    except Exception as e:
        logger.error(f"Error generating answer: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error generating answer: {str(e)}")

@app.post("/generate-stream")
async def generate_answer_stream(request: GenerateRequest):
    """Generate an answer with streaming response"""
    try:
        # Format context for the LLM
        context_text = format_context_for_llm(request.context)
        
        # Create RAG prompt
        prompt = create_rag_prompt(request.question, context_text)
        
        # Prepare request for Ollama
        ollama_request = {
            "model": request.model,
            "prompt": prompt,
            "stream": True,
            "options": {
                "temperature": request.temperature,
                "num_predict": request.max_tokens
            }
        }
        
        # Call Ollama API with streaming
        async with httpx.AsyncClient(timeout=120.0) as client:
            async with client.stream(
                "POST",
                f"{OLLAMA_BASE_URL}/api/generate",
                json=ollama_request
            ) as response:
                if response.status_code != 200:
                    error_text = await response.aread()
                    raise HTTPException(
                        status_code=500, 
                        detail=f"Ollama API error: {error_text.decode()}"
                    )
                
                async for line in response.aiter_lines():
                    if line.strip():
                        try:
                            data = json.loads(line)
                            if "response" in data:
                                yield f"data: {json.dumps({'token': data['response']})}\n\n"
                            if data.get("done", False):
                                yield f"data: {json.dumps({'done': True})}\n\n"
                                break
                        except json.JSONDecodeError:
                            continue
                            
    except httpx.TimeoutException:
        logger.error("Timeout while calling Ollama API")
        yield f"data: {json.dumps({'error': 'Request timeout'})}\n\n"
    except Exception as e:
        logger.error(f"Error generating streaming answer: {str(e)}")
        yield f"data: {json.dumps({'error': str(e)})}\n\n"

@app.post("/pull-model")
async def pull_model(model_name: str):
    """Pull a model from Ollama registry"""
    try:
        async with httpx.AsyncClient(timeout=300.0) as client:
            response = await client.post(
                f"{OLLAMA_BASE_URL}/api/pull",
                json={"name": model_name}
            )
            
            if response.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to pull model")
            
            return {"message": f"Model {model_name} pulled successfully"}
            
    except Exception as e:
        logger.error(f"Error pulling model: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error pulling model: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8012)
