# VinFast RAG Chatbot

A Retrieval-Augmented Generation (RAG) chatbot system that provides intelligent responses about VinFast vehicles and services. The system crawls data from various sources, processes it into embeddings, stores them in a vector database, and uses RAG architecture to generate accurate responses.

## Project Overview

This chatbot system consists of several integrated components:
- Web crawler for collecting VinFast-related data
- Document processing pipeline for text extraction and chunking
- Vector database storage for efficient retrieval
- RAG-based chat interface with conversation memory
- REST API for chat interactions
- Session management with Redis

## Tech Stack

### Core Technologies
- Python 3.7+
- FastAPI - Web framework
- LangChain - RAG implementation
- Google Gemini - LLM for response generation
- Pinecone - Vector database
- Redis - Session management
- HuggingFace - Embeddings (BAAI/bge-small-en-v1.5)

### Data Processing
- Playwright - Web crawling
- RecursiveCharacterTextSplitter - Document chunking
- Various document parsers (HTML, PDF, Text)

### Monitoring & Performance
- Custom performance monitoring decorators
- Logging system
- Response caching
- Rate limiting

## Installation

1. Clone the repository:
```bash
git clone <repository-url>
cd <project-directory>
```

2. Create and activate a virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Set up environment variables in `.env`:
```bash
# API Keys
PINECONE_API_KEY=your_pinecone_key
GOOGLE_API_KEY=your_google_key

# Server Settings
HOST=0.0.0.0
PORT=8000
DEBUG=True

# Redis Configuration
REDIS_HOST=redis://localhost:6379
SESSION_TIMEOUT=3600

# Vector Store Settings
PINECONE_INDEX_NAME=toronto-travel-vi
```

5. Start Redis server (required for session management)

## Usage

### Running the API Server

1. Start the FastAPI server:
```bash
uvicorn app.main:app --reload
```

2. Access the API documentation:
- Swagger UI: http://localhost:8000/docs
- ReDoc: http://localhost:8000/redoc

### API Endpoints

- `POST /chat/` - Send a message to the chatbot
- `GET /chat/session/{session_id}/history` - Get conversation history
- `GET /chat/stats` - Get chatbot statistics
- `GET /chat/models` - List available embedding models

### Example Chat Request:
```bash
curl -X POST "http://localhost:8000/chat/" \
     -H "Content-Type: application/json" \
     -d '{"message": "Tell me about VinFast VF8", "session_id": "optional-session-id"}'
```

## Features

### 1. Data Collection
- Web crawling with Playwright
- Support for multiple data sources (HTML, PDF, Text)
- Configurable crawling patterns and rules

### 2. Document Processing
- Intelligent text chunking
- Multiple document format support
- Metadata extraction

### 3. Vector Storage
- Efficient document embedding generation
- Pinecone vector database integration
- Configurable similarity search

### 4. RAG Implementation
- Context-aware response generation
- Conversation history management
- Response caching for improved performance

### 5. Session Management
- Redis-based session storage
- Conversation history tracking
- Configurable session timeouts

### 6. Performance & Monitoring
- Response time monitoring
- Error tracking and logging
- Rate limiting and cache management

## Future Improvements

1. Data Collection
- Add more data sources
- Implement regular data updates
- Improve metadata extraction

2. Language Support
- Add Vietnamese language model
- Implement language detection
- Multi-language response generation

3. Performance
- Implement batch processing
- Add request queuing
- Optimize vector search

4. User Experience
- Add user feedback collection
- Implement context-based suggestions
- Add support for images and rich media

## Project Structure
```
app/
├── api/            # API endpoints
├── core/           # Core chatbot logic
├── services/       # Business logic
├── tools/         # Data collection & processing
│   └── crawler/   # Web crawling components
└── utils/         # Helper utilities
```

## Overview

This project implements a chatbot that uses RAG architecture to provide accurate responses by retrieving relevant information from document sources. It combines the power of LangChain for orchestration, OpenAI's language models for generation, and Pinecone for vector storage.

## Technology Stack

- Python 3.7+
- LangChain
- OpenAI GPT Models 
- Pinecone Vector Database
- Streamlit (Web Interface)

## Project Structure

```
├── app/                    # Main application code
│   ├── api/               # API endpoints
│   ├── core/              # Core business logic
│   ├── services/          # Services layer
│   └── utils/             # Utility functions
├── materials/             # Document sources
├── src/                   # Source code
│   └── RAG_ChatBot.py    # Main chatbot implementation
└── .env                   # Environment configuration
```

## Setup

1. Clone the repository
```bash
git clone <repository-url>
cd <project-directory>
```

2. Install dependencies
```bash
pip install -r requirements.txt
```

3. Configure environment variables:
   - Create a `.env` file in the root directory
   - Add your API keys:
     ```
     OPENAI_API_KEY=your_openai_key
     PINECONE_API_KEY=your_pinecone_key
     ```

4. Setup Pinecone:
   - Create a Pinecone account
   - Create a new index for vector storage
   - Add your Pinecone API key to `.env`

## Dependencies

- langchain
- pinecone-client
- python-dotenv
- streamlit
- pypdf
- openai

## Note

Make sure to properly configure your API keys and environment variables before running the application. The chatbot's knowledge is limited to the documents provided in the materials directory.


