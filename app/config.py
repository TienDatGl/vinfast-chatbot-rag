from pydantic_settings import BaseSettings
from typing import Optional, Dict, Any, List
from dotenv import load_dotenv
import os

# Load .env file
load_dotenv()

class Settings(BaseSettings):
    # Project info
    PROJECT_NAME: str = os.getenv("PROJECT_NAME", "Vinfast Car Seller Assistant API")
    VERSION: str = os.getenv("VERSION", "1.0.0")
    DEBUG: bool = os.getenv("DEBUG", "false").lower() == "true"

    # Server settings
    HOST: str = os.getenv("HOST", "0.0.0.0")
    PORT: int = int(os.getenv("PORT", "8000"))
    WORKERS: int = int(os.getenv("WORKERS", "1"))

    # CORS settings
    ALLOWED_ORIGINS: List[str] = [
        "http://localhost",
        "http://localhost:3000",
        "http://localhost:8000",
    ]

    # API Keys
    OPENAI_API_KEY: Optional[str] = os.getenv("OPENAI_API_KEY")
    PINECONE_API_KEY: str = os.getenv("PINECONE_API_KEY", "")
    GOOGLE_API_KEY: str = os.getenv("GOOGLE_API_KEY", "")

    # Redis Configuration
    REDIS_HOST: str = os.getenv("REDIS_HOST", "redis://localhost:6379")
    SESSION_TIMEOUT: int = int(os.getenv("SESSION_TIMEOUT", "3600"))

    # Chatbot Config
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1500"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "150"))
    retriever_k: int = int(os.getenv("RETRIEVER_K", "4"))
    temperature: float = float(os.getenv("TEMPERATURE", "0.2"))
    max_tokens: int = int(os.getenv("MAX_TOKENS", "2048"))
    cache_size: int = int(os.getenv("CACHE_SIZE", "100"))
    max_question_length: int = int(os.getenv("MAX_QUESTION_LENGTH", "500"))

    # Embedding Models Configuration
    embedding_models: Dict[str, Dict[str, Any]] = {
        'multilingual': {
            'name': 'sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2',
            'dimension': 384
        },
        'vietnamese': {
            'name': 'keepitreal/vietnamese-sbert',
            'dimension': 768
        },
        'multilingual_large': {
            'name': 'sentence-transformers/distiluse-base-multilingual-cased',
            'dimension': 512
        },
        'bge': {
            'name': 'BAAI/bge-small-en-v1.5',
            'dimension': 384
        }
    }

    # Model Settings
    default_embedding_model: str = os.getenv("DEFAULT_EMBEDDING_MODEL", "multilingual")
    default_llm_model: str = os.getenv("DEFAULT_LLM_MODEL", "models/gemini-2.0-flash")

    # Vector Store Settings
    document_path: str = os.getenv("DOCUMENT_PATH", "./materials/torontoTravelAssistant.txt")
    pinecone_index_name: str = os.getenv("PINECONE_INDEX_NAME", "vinfast-assistant-vi")
    pinecone_namespace: str = os.getenv("PINECONE_NAMESPACE", "default")
    pinecone_metric: str = os.getenv("PINECONE_METRIC", "cosine")
    pinecone_region: str = os.getenv("PINECONE_REGION", "us-east-1")

    # Performance Settings
    batch_size: int = int(os.getenv("BATCH_SIZE", "32"))
    max_retries: int = int(os.getenv("MAX_RETRIES", "3"))
    timeout: int = int(os.getenv("TIMEOUT", "30"))

    # Logging Configuration
    log_level: str = os.getenv("LOG_LEVEL", "INFO")
    log_format: str = os.getenv("LOG_FORMAT", "%(asctime)s - %(name)s - %(levelname)s - %(message)s")

    # Rate Limiting
    rate_limit_calls: int = int(os.getenv("RATE_LIMIT_CALLS", "50"))
    rate_limit_period: int = int(os.getenv("RATE_LIMIT_PERIOD", "3600"))

    OUT_DIR: str = os.getenv("OUT_DIR", "./out")

    class Config:
        env_file = ".env"
        extra = "ignore"

# Create global settings object
settings = Settings()
