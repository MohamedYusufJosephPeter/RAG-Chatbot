# RAG ChatBot System

A Retrieval-Augmented Generation (RAG) ChatBot system that allows you to upload PDF documents and ask questions about their content. The system uses semantic search to find relevant information and generates answers using a local LLM.

## Architecture

- **Frontend**: Streamlit web interface
- **Backend**: FastAPI orchestration service
- **Embedding Service**: Sentence transformers for document processing
- **Generation Service**: Ollama with Llama3 for answer generation
- **Database**: PostgreSQL with pgvector extension for vector storage

## Features

- 📄 Upload PDF documents
- 🔍 Semantic search through document content
- 💬 Chat interface for asking questions
- 🤖 Local LLM integration with Ollama
- 📊 Document management and selection
- 🔧 Health monitoring for all services

## Prerequisites

1. **Docker and Docker Compose** (recommended)
2. **Python 3.11+** (for local development)
3. **PostgreSQL with pgvector extension**
4. **Ollama with Llama3 model**

## Quick Start with Docker

1. **Clone and navigate to the project directory**
   ```bash
   cd ChatBot
   ```

2. **Start all services with Docker Compose**
   ```bash
   docker-compose up -d
   ```

3. **Pull the Llama3 model in Ollama**
   ```bash
   docker exec -it rag_chatbot_ollama_1 ollama pull llama3
   ```

4. **Access the application**
   - Frontend: http://localhost:8501
   - Backend API: http://localhost:8010
   - Embedding Service: http://localhost:8011
   - Generation Service: http://localhost:8012

## Manual Setup (Local Development)

### 1. Database Setup

Install PostgreSQL with pgvector extension:

```bash
# Using Docker for PostgreSQL
docker run --name postgres-rag -e POSTGRES_PASSWORD=password -e POSTGRES_DB=rag_chatbot -p 5433:5432 -d pgvector/pgvector:pg15
```

### 2. Install Ollama

```bash
# Install Ollama
curl -fsSL https://ollama.ai/install.sh | sh

# Pull Llama3 model
ollama pull llama3

# Start Ollama service
ollama serve
```

### 3. Install Python Dependencies

```bash
# Install main requirements
pip install -r requirements.txt

# Or install service-specific requirements
pip install -r Backend/requirements.txt
pip install -r EmbeddingService/requirements.txt
pip install -r GenerationService/requirements.txt
pip install -r Frontend/requirements.txt
```

### 4. Start Services

Open 4 terminal windows and run each service:

**Terminal 1 - Backend:**
```bash
cd Backend
python main.py
```

**Terminal 2 - Embedding Service:**
```bash
cd EmbeddingService
python main.py
```

**Terminal 3 - Generation Service:**
```bash
cd GenerationService
python main.py
```

**Terminal 4 - Frontend:**
```bash
cd Frontend
streamlit run app.py
```

## Usage

1. **Access the web interface** at http://localhost:8501
2. **Upload a PDF document** using the sidebar
3. **Select the document** from the dropdown
4. **Ask questions** about the document content
5. **View sources** for each answer

## API Endpoints

### Backend (Port 8000)
- `GET /health` - Health check
- `POST /upload-document` - Upload PDF document
- `POST /ask-question` - Ask a question
- `GET /documents` - List documents

### Embedding Service (Port 8001)
- `GET /health` - Health check
- `POST /process-document` - Process uploaded document
- `POST /search` - Search for relevant chunks
- `GET /documents` - List processed documents

### Generation Service (Port 8002)
- `GET /health` - Health check
- `POST /generate` - Generate answer
- `GET /models` - List available models
- `POST /pull-model` - Pull a model

## Configuration

### Environment Variables

- `DATABASE_URL`: PostgreSQL connection string
- `OLLAMA_BASE_URL`: Ollama service URL (default: http://localhost:11434)

### Model Configuration

The system uses:
- **Embedding Model**: `sentence-transformers/all-MiniLM-L6-v2`
- **Generation Model**: `llama3` (via Ollama)

## Troubleshooting

### Common Issues

1. **Services not starting**
   - Check if all ports are available (8000, 8001, 8002, 8501, 5432, 11434)
   - Ensure PostgreSQL is running
   - Verify Ollama is installed and running

2. **Document upload fails**
   - Check if the PDF is not corrupted
   - Ensure sufficient disk space
   - Check embedding service logs

3. **No response from LLM**
   - Verify Ollama is running: `ollama list`
   - Check if llama3 model is installed: `ollama pull llama3`
   - Check generation service logs

4. **Database connection issues**
   - Verify PostgreSQL is running
   - Check database credentials
   - Ensure pgvector extension is installed

### Health Checks

Visit these URLs to check service health:
- Backend: http://localhost:8010/health
- Embedding Service: http://localhost:8011/health
- Generation Service: http://localhost:8012/health

## Development

### Project Structure

```
ChatBot/
├── Backend/                 # FastAPI orchestration service
│   ├── main.py
│   ├── requirements.txt
│   └── Dockerfile
├── EmbeddingService/        # Document processing and embeddings
│   ├── main.py
│   ├── requirements.txt
│   └── Dockerfile
├── GenerationService/       # LLM generation service
│   ├── main.py
│   ├── requirements.txt
│   └── Dockerfile
├── Frontend/               # Streamlit web interface
│   ├── app.py
│   └── requirements.txt
├── docker-compose.yml      # Docker orchestration
├── requirements.txt        # Main requirements
└── README.md              # This file
```

### Adding New Features

1. **New document types**: Modify `EmbeddingService/main.py`
2. **Different LLM models**: Update `GenerationService/main.py`
3. **UI improvements**: Edit `Frontend/app.py`
4. **API changes**: Update `Backend/main.py`

## License

This project is open source and available under the MIT License.
