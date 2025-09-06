# RAG ChatBot System - Technical Workflow Documentation

## Table of Contents
1. [System Overview](#system-overview)
2. [Technology Stack](#technology-stack)
3. [Architecture Diagram](#architecture-diagram)
4. [RAG Pipeline Workflow](#rag-pipeline-workflow)
5. [Document Processing & Chunking](#document-processing--chunking)
6. [Embedding Generation](#embedding-generation)
7. [Vector Storage & Retrieval](#vector-storage--retrieval)
8. [Generation Process](#generation-process)
9. [API Endpoints](#api-endpoints)
10. [Database Schema](#database-schema)
11. [Service Communication](#service-communication)
12. [Error Handling](#error-handling)
13. [Performance Considerations](#performance-considerations)
14. [Security Considerations](#security-considerations)

## System Overview

The RAG (Retrieval-Augmented Generation) ChatBot system is a microservices-based architecture that enables users to upload PDF documents and ask questions about their content. The system uses semantic search to retrieve relevant information and generates contextual answers using a local Large Language Model.

### Key Features
- **Document Upload**: PDF processing and text extraction
- **Semantic Search**: Vector-based similarity search
- **Contextual Generation**: RAG-powered answer generation
- **Source Attribution**: Traceable source references
- **Multi-document Support**: Manage multiple documents
- **Real-time Health Monitoring**: Service status tracking

## Technology Stack

### Frontend
- **Framework**: Streamlit 1.28.1
- **Language**: Python 3.11+
- **UI Components**: Native Streamlit components
- **HTTP Client**: Requests 2.31.0

### Backend Services
- **Orchestration**: FastAPI 0.104.1
- **Web Server**: Uvicorn 0.24.0
- **HTTP Client**: HTTPX 0.25.2
- **Data Validation**: Pydantic 2.5.0

### Embedding Service
- **ML Framework**: Sentence Transformers 2.2.2
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **PDF Processing**: PyPDF2 3.0.1 / pypdf 3.0.0
- **Vector Operations**: NumPy 1.24.3, Scikit-learn 1.3.0
- **Database ORM**: SQLAlchemy 2.0.23

### Generation Service
- **LLM Integration**: Ollama (Local)
- **Model**: Llama3
- **HTTP Client**: HTTPX 0.25.2
- **Streaming Support**: FastAPI streaming responses

### Database
- **Primary Database**: PostgreSQL 15
- **Vector Extension**: pgvector
- **Connection Pool**: SQLAlchemy with psycopg2-binary 2.9.9

### Infrastructure
- **Containerization**: Docker & Docker Compose
- **Process Management**: Python subprocess
- **File Storage**: Local filesystem (temp uploads)

## Architecture Diagram

```
┌─────────────────┐    ┌─────────────────┐    ┌─────────────────┐
│   Frontend      │    │   Backend       │    │  Embedding      │
│   (Streamlit)   │◄──►│   (FastAPI)     │◄──►│  Service        │
│   Port: 8501    │    │   Port: 8000    │    │  Port: 8001     │
└─────────────────┘    └─────────────────┘    └─────────────────┘
                                │                        │
                                │                        │
                                ▼                        ▼
                       ┌─────────────────┐    ┌─────────────────┐
                       │  Generation     │    │   PostgreSQL    │
                       │  Service        │    │   + pgvector    │
                       │  Port: 8002     │    │   Port: 5433    │
                       └─────────────────┘    └─────────────────┘
                                │
                                │
                                ▼
                       ┌─────────────────┐
                       │     Ollama      │
                       │   Port: 11434   │
                       └─────────────────┘
```

## RAG Pipeline Workflow

### 1. Document Upload Flow
```
User Upload PDF → Backend → Embedding Service → Database
     ↓              ↓           ↓                ↓
  Streamlit    FastAPI    Text Extraction   Vector Storage
  Interface    Router     + Chunking       + Metadata
```

### 2. Question Answering Flow
```
User Question → Backend → Embedding Service → Generation Service
     ↓            ↓           ↓                    ↓
  Streamlit   FastAPI    Vector Search        LLM Generation
  Interface   Router     + Retrieval          + Context
```

## Document Processing & Chunking

### Text Extraction Process
```python
def extract_text_from_pdf(file_path: str) -> str:
    """Extract text from PDF using PyPDF2/pypdf"""
    with open(file_path, 'rb') as file:
        pdf_reader = PyPDF2.PdfReader(file)
        text = ""
        for page in pdf_reader.pages:
            text += page.extract_text() + "\n"
    return text
```

### Chunking Strategy
```python
def chunk_text(text: str, chunk_size: int = 500, overlap: int = 50) -> List[str]:
    """Split text into overlapping chunks for better context retention"""
    words = text.split()
    chunks = []
    
    for i in range(0, len(words), chunk_size - overlap):
        chunk = " ".join(words[i:i + chunk_size])
        if chunk.strip():
            chunks.append(chunk.strip())
    
    return chunks
```

### Chunking Parameters
- **Chunk Size**: 500 words (configurable)
- **Overlap**: 50 words (10% overlap for context continuity)
- **Strategy**: Word-based splitting with overlap
- **Filtering**: Empty chunks are discarded

### Chunk Metadata
Each chunk stores:
- **Unique ID**: UUID4 identifier
- **Document ID**: Reference to source document
- **Chunk Index**: Sequential position in document
- **Content**: Actual text content
- **Embedding**: Vector representation (384 dimensions)

## Embedding Generation

### Model Specifications
- **Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Dimensions**: 384
- **Max Sequence Length**: 256 tokens
- **Architecture**: DistilBERT-based
- **Performance**: Optimized for speed vs. accuracy

### Embedding Process
```python
def generate_embedding(text: str) -> List[float]:
    """Generate embedding using sentence transformers"""
    model = SentenceTransformer('sentence-transformers/all-MiniLM-L6-v2')
    embedding = model.encode(text).tolist()
    return embedding
```

### Vector Operations
- **Similarity Metric**: Cosine similarity
- **Search Algorithm**: Brute force (suitable for small-medium datasets)
- **Top-K Retrieval**: Configurable (default: 5)
- **Normalization**: L2 normalization for cosine similarity

## Vector Storage & Retrieval

### Database Schema
```sql
-- Documents table
CREATE TABLE documents (
    id VARCHAR PRIMARY KEY,
    filename VARCHAR NOT NULL,
    title VARCHAR,
    created_at VARCHAR
);

-- Document chunks table
CREATE TABLE document_chunks (
    id VARCHAR PRIMARY KEY,
    document_id VARCHAR NOT NULL,
    chunk_index INTEGER NOT NULL,
    content TEXT NOT NULL,
    embedding TEXT NOT NULL  -- JSON string of vector
);
```

### Vector Search Process
```python
def search_chunks(query: str, top_k: int = 5) -> List[dict]:
    """Semantic search using cosine similarity"""
    # 1. Generate query embedding
    query_embedding = model.encode(query).tolist()
    
    # 2. Retrieve all chunks
    chunks = db.query(DocumentChunk).all()
    
    # 3. Calculate similarities
    similarities = []
    for chunk in chunks:
        chunk_embedding = json.loads(chunk.embedding)
        similarity = cosine_similarity([query_embedding], [chunk_embedding])[0][0]
        similarities.append((chunk, similarity))
    
    # 4. Sort and return top-k
    similarities.sort(key=lambda x: x[1], reverse=True)
    return similarities[:top_k]
```

### Performance Optimizations
- **Batch Processing**: Process multiple chunks simultaneously
- **Connection Pooling**: Reuse database connections
- **Caching**: Model loading and embedding generation
- **Indexing**: Future enhancement with vector indexes

## Generation Process

### RAG Prompt Engineering
```python
def create_rag_prompt(question: str, context: str) -> str:
    """Create optimized prompt for RAG generation"""
    prompt = f"""You are a helpful assistant that answers questions based on the provided context. 
Use only the information from the context to answer the question. If the context doesn't contain enough information to answer the question, say so.

Context:
{context}

Question: {question}

Answer:"""
    return prompt
```

### Context Formatting
```python
def format_context_for_llm(context_chunks: List[dict]) -> str:
    """Format retrieved chunks for LLM input"""
    formatted_context = "Relevant information from the document:\n\n"
    
    for i, chunk in enumerate(context_chunks, 1):
        formatted_context += f"Source {i}:\n{chunk['content']}\n\n"
    
    return formatted_context.strip()
```

### Ollama Integration
- **Model**: Llama3 (local)
- **API Endpoint**: `http://localhost:11434/api/generate`
- **Parameters**: Temperature, max_tokens, streaming
- **Timeout**: 120 seconds for generation
- **Error Handling**: Graceful fallback and retry logic

### Generation Parameters
```json
{
    "model": "llama3",
    "prompt": "formatted_rag_prompt",
    "stream": false,
    "options": {
        "temperature": 0.7,
        "num_predict": 512
    }
}
```

## API Endpoints

### Backend Service (Port 8000)
```
GET  /health                    - Health check
POST /upload-document           - Upload PDF document
POST /ask-question              - Ask question with RAG
GET  /documents                 - List all documents
```

### Embedding Service (Port 8001)
```
GET  /health                    - Health check
POST /process-document          - Process uploaded PDF
POST /search                    - Semantic search chunks
GET  /documents                 - List processed documents
DELETE /documents/{id}          - Delete document
```

### Generation Service (Port 8002)
```
GET  /health                    - Health check
POST /generate                  - Generate answer
POST /generate-stream           - Streaming generation
GET  /models                    - List available models
POST /pull-model                - Pull model from registry
```

## Service Communication

### Inter-Service Communication
```python
# Backend to Embedding Service
async with httpx.AsyncClient() as client:
    response = await client.post(
        "http://localhost:8001/process-document",
        files={"file": (filename, file_content, "application/pdf")},
        timeout=300.0
    )

# Backend to Generation Service
async with httpx.AsyncClient() as client:
    response = await client.post(
        "http://localhost:8002/generate",
        json={
            "question": question,
            "context": relevant_chunks,
            "model": "llama3"
        },
        timeout=60.0
    )
```

### Error Propagation
- **HTTP Status Codes**: Proper error codes (400, 500, 504)
- **Error Messages**: Descriptive error responses
- **Timeout Handling**: Configurable timeouts per service
- **Retry Logic**: Automatic retry for transient failures

## Error Handling

### Service-Level Error Handling
```python
try:
    # Service operation
    result = await perform_operation()
    return result
except httpx.TimeoutException:
    logger.error("Service timeout")
    raise HTTPException(status_code=504, detail="Service timeout")
except Exception as e:
    logger.error(f"Service error: {str(e)}")
    raise HTTPException(status_code=500, detail=f"Service error: {str(e)}")
```

### Database Error Handling
- **Connection Errors**: Automatic reconnection
- **Transaction Rollback**: On operation failure
- **Constraint Violations**: Proper error messages
- **Deadlock Handling**: Retry with exponential backoff

### Frontend Error Handling
- **User-Friendly Messages**: Clear error descriptions
- **Graceful Degradation**: Partial functionality on errors
- **Retry Mechanisms**: User-initiated retry options
- **Status Indicators**: Visual error states

## Performance Considerations

### Optimization Strategies
1. **Model Caching**: Load sentence transformer once
2. **Connection Pooling**: Reuse database connections
3. **Batch Processing**: Process multiple operations together
4. **Async Operations**: Non-blocking I/O operations
5. **Memory Management**: Efficient chunk processing

### Scalability Considerations
- **Horizontal Scaling**: Multiple service instances
- **Load Balancing**: Distribute requests across instances
- **Database Sharding**: Partition by document or user
- **Caching Layer**: Redis for frequent queries
- **CDN Integration**: Static asset delivery

### Monitoring & Metrics
- **Response Times**: Per-endpoint performance tracking
- **Error Rates**: Service reliability monitoring
- **Resource Usage**: CPU, memory, disk utilization
- **Throughput**: Requests per second
- **Database Performance**: Query execution times

## Security Considerations

### Data Protection
- **File Validation**: PDF format verification
- **Size Limits**: Maximum file size restrictions
- **Input Sanitization**: Prevent injection attacks
- **Access Control**: Service-level authentication (future)

### Network Security
- **CORS Configuration**: Controlled cross-origin access
- **HTTPS Support**: Encrypted communication (production)
- **Rate Limiting**: Prevent abuse and DoS attacks
- **Input Validation**: Pydantic model validation

### Privacy Considerations
- **Data Retention**: Configurable data cleanup
- **Local Processing**: No external data transmission
- **Audit Logging**: Operation tracking and monitoring
- **GDPR Compliance**: Data deletion capabilities

## Deployment Architecture

### Development Environment
```
Local Machine:
├── Python Virtual Environments (per service)
├── PostgreSQL (Docker container)
├── Ollama (local installation)
└── Services (direct Python execution)
```

### Production Environment
```
Docker Compose:
├── Frontend Container (Streamlit)
├── Backend Container (FastAPI)
├── Embedding Service Container
├── Generation Service Container
├── PostgreSQL Container (with pgvector)
└── Ollama Container
```

### Environment Variables
```bash
# Database
DATABASE_URL=postgresql://postgres:password@localhost:5433/rag_chatbot

# Services
BACKEND_URL=http://localhost:8000
EMBEDDING_URL=http://localhost:8001
GENERATION_URL=http://localhost:8002

# Models
EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
GENERATION_MODEL=llama3

# Configuration
CHUNK_SIZE=500
CHUNK_OVERLAP=50
TOP_K_RESULTS=5
```

## Future Enhancements

### Planned Features
1. **Vector Indexing**: FAISS or Pinecone integration
2. **Multiple Document Types**: Support for Word, TXT, etc.
3. **User Authentication**: Multi-user support
4. **Advanced Chunking**: Semantic chunking strategies
5. **Model Fine-tuning**: Custom embedding models
6. **Analytics Dashboard**: Usage and performance metrics
7. **API Rate Limiting**: Production-ready throttling
8. **Caching Layer**: Redis integration for performance

### Technical Improvements
1. **Microservices Orchestration**: Kubernetes deployment
2. **Message Queues**: Async processing with Redis/RabbitMQ
3. **Monitoring Stack**: Prometheus + Grafana
4. **Logging Aggregation**: ELK stack integration
5. **CI/CD Pipeline**: Automated testing and deployment
6. **Load Testing**: Performance validation
7. **Security Hardening**: Production security measures

---

This technical workflow document provides a comprehensive overview of the RAG ChatBot system architecture, implementation details, and operational considerations. It serves as both technical documentation and a guide for system maintenance and enhancement.
