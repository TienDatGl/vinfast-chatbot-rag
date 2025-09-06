from pydantic import BaseModel, Field
from typing import List, Optional, Dict, Any
from datetime import datetime

class ChatRequest(BaseModel):
    message: str = Field(..., max_length=500, description="User's question")
    session_id: Optional[str] = Field(None, description="Session ID for memory")
    embedding_model: Optional[str] = Field("multilingual", description="Embedding model to use")

class ChatResponse(BaseModel):
    response: str
    session_id: str
    timestamp: datetime
    processing_time: Optional[float] = None
    cached: bool = False

class SessionInfo(BaseModel):
    session_id: str
    message_count: int
    created_at: datetime
    last_activity: datetime
    embedding_model: str

class ConversationHistory(BaseModel):
    session_id: str
    messages: List[Dict[str, Any]]
    total_messages: int

class ChatbotStats(BaseModel):
    initialized: bool
    embedding_model: str
    cache_size: int
    total_sessions: int
    uptime: str

class HealthCheck(BaseModel):
    status: str
    timestamp: datetime
    services: Dict[str, str]