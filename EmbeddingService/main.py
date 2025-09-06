from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from typing import List, Optional
import uvicorn
import os
import uuid
import logging
from sentence_transformers import SentenceTransformer
try:
    import PyPDF2
except ImportError:
    try:
        import pypdf as PyPDF2
    except ImportError:
        raise ImportError("Please install PyPDF2 or pypdf: pip install PyPDF2 or pip install pypdf")
import numpy as np
from sqlalchemy import create_engine, text, Column, String, Text, Float, Integer
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
import json
from sklearn.metrics.pairwise import cosine_similarity

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

app = FastAPI(title="Embedding Service", version="1.0.0")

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

# Database models
Base = declarative_base()

class Document(Base):
    __tablename__ = "documents"
    
    id = Column(String, primary_key=True)
    filename = Column(String, nullable=False)
    title = Column(String)
    created_at = Column(String)

class DocumentChunk(Base):
    __tablename__ = "document_chunks"
    
    id = Column(String, primary_key=True)
    document_id = Column(String, nullable=False)
    chunk_index = Column(Integer, nullable=False)
    content = Column(Text, nullable=False)
    embedding = Column(Text, nullable=False)  # JSON string of embedding vector

# Initialize sentence transformer model
logger.info("Loading sentence transformer model...")
model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
logger.info("Model loaded successfully")

# Pydantic models
class SearchRequest(BaseModel):
    query: str
    document_id: Optional[str] = None
    top_k: int = 5

class SearchResponse(BaseModel):
    chunks: List[dict]
    query_embedding: List[float]

class ProcessDocumentResponse(BaseModel):
    document_id: str
    chunks_processed: int
    message: str

class DocumentInfo(BaseModel):
    id: str
    filename: str
    title: str
    created_at: str
    chunks_count: int

def create_tables():
    """Create database tables if they don't exist"""
    try:
        # Enable pgvector extension
        with engine.connect() as conn:
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()
        
        # Create tables
        Base.metadata.create_all(bind=engine)
        logger.info("Database tables created successfully")
    except Exception as e:
        logger.error(f"Error creating tables: {str(e)}")

def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks"""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk.strip())
    
    return chunks

def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF file"""
    text = ""
    try:
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page in pdf_reader.pages:
                text += page.extract_text() + "\n"
    except Exception as e:
        logger.error(f"Error extracting text from PDF: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error extracting text from PDF: {str(e)}")
    
    return text

@app.on_event("startup")
async def startup_event():
    """Initialize database on startup"""
    create_tables()

@app.get("/health")
async def health_check():
    """Health check endpoint"""
    return {"status": "healthy", "service": "embedding_service"}

@app.post("/process-document", response_model=ProcessDocumentResponse)
async def process_document(file: UploadFile = File(...)):
    """Process uploaded PDF document and create embeddings"""
    if not file.filename.endswith('.pdf'):
        raise HTTPException(status_code=400, detail="Only PDF files are supported")
    
    try:
        # Generate unique document ID
        document_id = str(uuid.uuid4())
        
        # Save uploaded file temporarily
        os.makedirs("temp_uploads", exist_ok=True)
        file_path = f"temp_uploads/{file.filename}"
        
        with open(file_path, "wb") as buffer:
            content = await file.read()
            buffer.write(content)
        
        # Extract text from PDF
        text = extract_text_from_pdf(file_path)
        
        if not text.strip():
            raise HTTPException(status_code=400, detail="No text found in PDF")
        
        # Split text into chunks
        chunks = chunk_text(text)
        logger.info(f"Created {len(chunks)} chunks from document")
        
        # Create document record
        db = SessionLocal()
        try:
            document = Document(
                id=document_id,
                filename=file.filename,
                title=file.filename.replace('.pdf', ''),
                created_at=str(uuid.uuid4())  # Simple timestamp placeholder
            )
            db.add(document)
            
            # Process each chunk
            for i, chunk in enumerate(chunks):
                # Generate embedding
                embedding = model.encode(chunk).tolist()
                
                # Create chunk record
                chunk_record = DocumentChunk(
                    id=str(uuid.uuid4()),
                    document_id=document_id,
                    chunk_index=i,
                    content=chunk,
                    embedding=json.dumps(embedding)
                )
                db.add(chunk_record)
            
            db.commit()
            logger.info(f"Successfully processed document {document_id} with {len(chunks)} chunks")
            
        except Exception as e:
            db.rollback()
            logger.error(f"Database error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
        finally:
            db.close()
        
        # Clean up temporary file
        os.remove(file_path)
        
        return ProcessDocumentResponse(
            document_id=document_id,
            chunks_processed=len(chunks),
            message="Document processed successfully"
        )
        
    except Exception as e:
        logger.error(f"Error processing document: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error processing document: {str(e)}")

@app.post("/search", response_model=SearchResponse)
async def search_chunks(request: SearchRequest):
    """Search for relevant chunks using semantic similarity"""
    try:
        # Generate query embedding
        query_embedding = model.encode(request.query).tolist()
        
        db = SessionLocal()
        try:
            # Get all chunks (or filter by document_id if specified)
            if request.document_id:
                chunks_query = db.query(DocumentChunk).filter(
                    DocumentChunk.document_id == request.document_id
                )
            else:
                chunks_query = db.query(DocumentChunk)
            
            chunks = chunks_query.all()
            
            if not chunks:
                return SearchResponse(chunks=[], query_embedding=query_embedding)
            
            # Calculate similarities
            similarities = []
            for chunk in chunks:
                chunk_embedding = json.loads(chunk.embedding)
                similarity = cosine_similarity(
                    [query_embedding], 
                    [chunk_embedding]
                )[0][0]
                similarities.append((chunk, similarity))
            
            # Sort by similarity and get top_k
            similarities.sort(key=lambda x: x[1], reverse=True)
            top_chunks = similarities[:request.top_k]
            
            # Format response
            result_chunks = []
            for chunk, similarity in top_chunks:
                result_chunks.append({
                    "id": chunk.id,
                    "content": chunk.content,
                    "similarity": float(similarity),
                    "document_id": chunk.document_id,
                    "chunk_index": chunk.chunk_index
                })
            
            return SearchResponse(
                chunks=result_chunks,
                query_embedding=query_embedding
            )
            
        finally:
            db.close()
            
    except Exception as e:
        logger.error(f"Error searching chunks: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error searching chunks: {str(e)}")

@app.get("/documents", response_model=List[DocumentInfo])
async def list_documents():
    """List all processed documents"""
    try:
        db = SessionLocal()
        try:
            documents = db.query(Document).all()
            result = []
            
            for doc in documents:
                chunks_count = db.query(DocumentChunk).filter(
                    DocumentChunk.document_id == doc.id
                ).count()
                
                result.append(DocumentInfo(
                    id=doc.id,
                    filename=doc.filename,
                    title=doc.title,
                    created_at=doc.created_at,
                    chunks_count=chunks_count
                ))
            
            return result
            
        finally:
            db.close()
            
    except Exception as e:
        logger.error(f"Error listing documents: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error listing documents: {str(e)}")

@app.delete("/documents/{document_id}")
async def delete_document(document_id: str):
    """Delete a document and all its chunks"""
    try:
        db = SessionLocal()
        try:
            # Delete chunks first
            db.query(DocumentChunk).filter(
                DocumentChunk.document_id == document_id
            ).delete()
            
            # Delete document
            db.query(Document).filter(Document.id == document_id).delete()
            
            db.commit()
            return {"message": "Document deleted successfully"}
            
        except Exception as e:
            db.rollback()
            logger.error(f"Database error: {str(e)}")
            raise HTTPException(status_code=500, detail=f"Database error: {str(e)}")
        finally:
            db.close()
            
    except Exception as e:
        logger.error(f"Error deleting document: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Error deleting document: {str(e)}")

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8011)
