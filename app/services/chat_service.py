from typing import Tuple, Optional, Dict, Any
import time
import logging

from app.core.chatbot import VinfastChatBot
from app.core.memory_manager import SessionMemoryManager
from app.models import ChatResponse
from datetime import datetime

logger = logging.getLogger(__name__)

class ChatService:
    """Service layer for chat operations"""
    
    def __init__(self, memory_manager: SessionMemoryManager):
        self.memory_manager = memory_manager
        self._chatbots: Dict[str, VinfastChatBot] = {}
    
    def _get_chatbot(self, embedding_model: str) -> VinfastChatBot:
        """Get or create chatbot instance for embedding model"""
        if embedding_model not in self._chatbots:
            self._chatbots[embedding_model] = VinfastChatBot(embedding_model)
        return self._chatbots[embedding_model]
    
    async def chat(self, message: str, session_id: Optional[str] = None, 
                   embedding_model: str = None) -> ChatResponse:
        """Process chat message"""
        start_time = time.time()
        
        try:
            # Get or create session
            session_id, session_data = self.memory_manager.get_or_create_session(
                session_id, embedding_model
            )
            
            # Get chatbot for this embedding model
            embedding_model = session_data["embedding_model"]
            chatbot = self._get_chatbot(embedding_model)
            
            # Get conversation history
            chat_history = []
            if "messages" in session_data:
                for msg in session_data["messages"][-5:]:  # Get last 5 messages
                    chat_history.append({
                        "human": msg["question"],
                        "assistant": msg["response"]
                    })
            
            # Get response with history
            response, cached = await chatbot.ask(message, chat_history)
            
            # Add to session memory
            self.memory_manager.add_message(session_id, message, response)
            
            processing_time = time.time() - start_time
            
            return ChatResponse(
                response=response,
                session_id=session_id,
                timestamp=datetime.now(),
                processing_time=processing_time,
                cached=cached
            )
            
        except Exception as e:
            logger.error(f"Error in chat service: {e}")
            raise
    
    def get_conversation_history(self, session_id: str) -> Optional[Dict]:
        """Get conversation history"""
        session_info = self.memory_manager.get_session_info(session_id)
        if not session_info:
            return None
        
        session_data = self.memory_manager.active_sessions.get(session_id)
        if not session_data:
            session_data = self.memory_manager._load_session_from_redis(session_id)
        
        if session_data:
            return {
                "session_id": session_id,
                "messages": session_data.get("messages", []),
                "total_messages": len(session_data.get("messages", []))
            }
        return None
    
    def get_chatbot_stats(self) -> Dict[str, Any]:
        """Get chatbot statistics"""
        stats = {
            "total_chatbot_instances": len(self._chatbots),
            "active_sessions": len(self.memory_manager.active_sessions),
            "available_models": list(VinfastChatBot.get_available_models().keys()),
            "chatbot_stats": {}
        }
        
        for model, chatbot in self._chatbots.items():
            stats["chatbot_stats"][model] = chatbot.get_stats()
        
        return stats