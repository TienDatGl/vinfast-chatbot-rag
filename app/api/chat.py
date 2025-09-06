from fastapi import APIRouter, HTTPException, Depends
from typing import Dict, Any

from app.models import ChatRequest, ChatResponse, SessionInfo, ConversationHistory, ChatbotStats
from app.services.chat_service import ChatService
from app.core.memory_manager import SessionMemoryManager
from app.config import settings

router = APIRouter(prefix="/chat", tags=["chat"])

# Dependencies
def get_memory_manager():
    return SessionMemoryManager(settings.REDIS_HOST, settings.SESSION_TIMEOUT)

def get_chat_service(memory_manager: SessionMemoryManager = Depends(get_memory_manager)):
    return ChatService(memory_manager)

@router.post("/", response_model=ChatResponse)
async def chat_endpoint(
    request: ChatRequest,
    chat_service: ChatService = Depends(get_chat_service)
):
    """Main chat endpoint"""
    try:
        response = await chat_service.chat(
            message=request.message,
            session_id=request.session_id,
            embedding_model=request.embedding_model
        )
        return response
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Chat error: {str(e)}")

@router.get("/session/{session_id}/info", response_model=SessionInfo)
async def get_session_info(
    session_id: str,
    memory_manager: SessionMemoryManager = Depends(get_memory_manager)
):
    """Get session information"""
    session_info = memory_manager.get_session_info(session_id)
    if not session_info:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return SessionInfo(**session_info)

@router.get("/session/{session_id}/history", response_model=ConversationHistory)
async def get_conversation_history(
    session_id: str,
    chat_service: ChatService = Depends(get_chat_service)
):
    """Get conversation history"""
    history = chat_service.get_conversation_history(session_id)
    if not history:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return ConversationHistory(**history)

@router.delete("/session/{session_id}")
async def delete_session(
    session_id: str,
    memory_manager: SessionMemoryManager = Depends(get_memory_manager)
):
    """Delete session"""
    success = memory_manager.delete_session(session_id)
    if not success:
        raise HTTPException(status_code=404, detail="Session not found")
    
    return {"message": "Session deleted successfully"}

@router.get("/stats", response_model=ChatbotStats)
async def get_chatbot_stats(
    chat_service: ChatService = Depends(get_chat_service)
):
    """Get chatbot statistics"""
    stats = chat_service.get_chatbot_stats()
    
    return ChatbotStats(
        initialized=len(stats["chatbot_stats"]) > 0,
        embedding_model=list(stats["chatbot_stats"].keys())[0] if stats["chatbot_stats"] else "none",
        cache_size=sum(s.get("cache_size", 0) for s in stats["chatbot_stats"].values()),
        total_sessions=stats["active_sessions"],
        uptime="N/A"  # Could be implemented with app startup time
    )

@router.get("/models")
async def get_available_models():
    """Get available embedding models"""
    from app.core.chatbot import VinfastChatBot
    return {
        "available_models": VinfastChatBot.get_available_models(),
        "default_model": settings.default_embedding_model
    }
