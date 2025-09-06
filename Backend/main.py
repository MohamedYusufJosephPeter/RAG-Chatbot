from fastapi import FastAPI, File, UploadFile, HTTPException, Depends
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import os
import asyncio
import httpx
from sqlalchemy import create_engine, text
from sqlalchemy.orm import sessionmaker
import logging

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="RAG ChatBot API", version="1.0.0")

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Database configuration
DATABASE_URL = "postgresql://postgres:password@localhost:5433/rag_chatbot"
engine = create_engine(DATABASE_URL)
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

# Pydantic models
class QuestionRequest(BaseModel):
    question: str
    document_id: Optional[str] = None

class QuestionResponse(BaseModel):
    answer: str
    sources: List[str]

class DocumentUploadResponse(BaseModel):
    document_id: str
    message: str
    chunks_processed: int

class HealthResponse(BaseModel):
    status: str
    services: dict

# Dependency to get database session
def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

@app.get("/health", response_model=HealthResponse)
async def health_check():
    """Health check endpoint"""
    services = {}
    
    # Check database connection
    try:
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        services["database"] = "healthy"
    except Exception as e:
        services["database"] = f"unhealthy: {str(e)}"
    
    # Check embedding service
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:8011/health", timeout=5.0)
            services["embedding_service"] = "healthy" if response.status_code == 200 else "unhealthy"
    except Exception as e:
        services["embedding_service"] = f"unhealthy: {str(e)}"
    
    # Check generation service
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:8012/health", timeout=5.0)
            services["generation_service"] = "healthy" if response.status_code == 200 else "unhealthy"
    except Exception as e:
        services["generation_service"] = f"unhealthy: {str(e)}"
    
    return HealthResponse(
        status="healthy" if all("unhealthy" not in status for status in services.values()) else "degraded",
        services=services
    )

@app.post("/upload-document", response_model=DocumentUploadResponse)
async def upload_document(file: UploadFile = File(...)):
    """Upload and process a PDF document"""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    try:
        # Save uploaded file temporarily
        os.makedirs("temp_uploads", exist_ok=True)
        file_path = f"temp_uploads/{file.filename}"
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Send to embedding service for processing
        async with httpx.AsyncClient() as client:
            with open(file_path, "rb") as f:
                files = {"file": (file.filename, f, "application/pdf")}
                response = await client.post(
                    "http://localhost:8011/process-document",
                    files=files,
                    timeout=300.0  # 5 minutes timeout for document processing
                )
                
                if response.status_code != 200:
                    raise HTTPException(status_code=500, detail="Failed to process document")
                
                result = response.json()
                
        # Clean up temporary file
        os.remove(file_path)
        
        return DocumentUploadResponse(
            document_id=result["document_id"],
            message="Document processed successfully",
            chunks_processed=result["chunks_processed"]
        )
        
    except Exception as e:
        logger.error(f"Error processing document: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")

@app.post("/ask-question", response_model=QuestionResponse)
async def ask_question(request: QuestionRequest):
    """Ask a question and get RAG-based answer"""
    try:
        # Get relevant chunks from embedding service
        async with httpx.AsyncClient() as client:
            search_response = await client.post(
                "http://localhost:8011/search",
                json={
                    "query": request.question,
                    "document_id": request.document_id,
                    "top_k": 5
                },
                timeout=30.0
            )
            
            if search_response.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to search for relevant content")
            
            search_result = search_response.json()
            relevant_chunks = search_result["chunks"]
            
        # Generate answer using generation service
        async with httpx.AsyncClient() as client:
            generation_response = await client.post(
                "http://localhost:8012/generate",
                json={
                    "question": request.question,
                    "context": relevant_chunks,
                    "model": "llama3"
                },
                timeout=60.0
            )
            
            if generation_response.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to generate answer")
            
            generation_result = generation_response.json()
            
        return QuestionResponse(
            answer=generation_result["answer"],
            sources=[chunk["content"][:100] + "..." for chunk in relevant_chunks]
        )
        
    except Exception as e:
        logger.error(f"Error processing question: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing question: {str(e)}")

@app.get("/documents")
async def list_documents():
    """List all processed documents"""
    try:
        async with httpx.AsyncClient() as client:
            response = await client.get("http://localhost:8011/documents", timeout=10.0)
            
            if response.status_code != 200:
                raise HTTPException(status_code=500, detail="Failed to retrieve documents")
            
            return response.json()
            
    except Exception as e:
        logger.error(f"Error retrieving documents: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error retrieving documents: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8010)
