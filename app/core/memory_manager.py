import redis
import json
import uuid
from datetime import datetime, timedelta
from typing import Dict, Optional, List, Tuple
import logging
from app.config import settings


logger = logging.getLogger(__name__)

class SessionMemoryManager:
    """Manage chatbot sessions with Redis persistence"""
    
    def __init__(self, redis_url: str, session_timeout: int = 3600):
        self.redis_client = redis.from_url(redis_url, decode_responses=True)
        self.session_timeout = session_timeout
        self.active_sessions: Dict[str, Dict] = {}
    
    def get_or_create_session(self, session_id: Optional[str] = None, embedding_model: str = None) -> Tuple[str, Dict]:
        """Get or create session"""
        if not session_id:
            session_id = str(uuid.uuid4())
        
        embedding_model = embedding_model or settings.default_embedding_model
        
        # Check active sessions
        if session_id in self.active_sessions:
            self._update_session_activity(session_id)
            return session_id, self.active_sessions[session_id]
        
        # Load from Redis or create new
        session_data = self._load_session_from_redis(session_id)
        if not session_data:
            session_data = {
                "session_id": session_id,
                "embedding_model": embedding_model,
                "messages": [],
                "created_at": datetime.now().isoformat(),
                "last_activity": datetime.now().isoformat()
            }
        
        self.active_sessions[session_id] = session_data
        self._update_session_activity(session_id)
        
        return session_id, session_data
    
    def add_message(self, session_id: str, question: str, response: str):
        """Add message to session history"""
        if session_id not in self.active_sessions:
            return
        
        message = {
            "question": question,
            "response": response,
            "timestamp": datetime.now().isoformat()
        }
        
        self.active_sessions[session_id]["messages"].append(message)
        self._save_session_to_redis(session_id)
    
    def _load_session_from_redis(self, session_id: str) -> Optional[Dict]:
        """Load session from Redis"""
        try:
            session_data = self.redis_client.get(f"chatbot_session:{session_id}")
            if session_data:
                return json.loads(session_data)
        except Exception as e:
            logger.error(f"Error loading session {session_id}: {e}")
        return None
    
    def _save_session_to_redis(self, session_id: str):
        """Save session to Redis"""
        try:
            if session_id not in self.active_sessions:
                return
            
            session_data = self.active_sessions[session_id]
            self.redis_client.setex(
                f"chatbot_session:{session_id}",
                self.session_timeout,
                json.dumps(session_data)
            )
        except Exception as e:
            logger.error(f"Error saving session {session_id}: {e}")
    
    def _update_session_activity(self, session_id: str):
        """Update session activity"""
        if session_id in self.active_sessions:
            self.active_sessions[session_id]["last_activity"] = datetime.now().isoformat()
            self._save_session_to_redis(session_id)
    
    def get_session_info(self, session_id: str) -> Optional[Dict]:
        """Get session info"""
        session_data = self.active_sessions.get(session_id)
        if not session_data:
            session_data = self._load_session_from_redis(session_id)
        
        if session_data:
            return {
                "session_id": session_id,
                "message_count": len(session_data.get("messages", [])),
                "created_at": session_data.get("created_at"),
                "last_activity": session_data.get("last_activity"),
                "embedding_model": session_data.get("embedding_model")
            }
        return None
    
    def delete_session(self, session_id: str) -> bool:
        """Delete session"""
        try:
            if session_id in self.active_sessions:
                del self.active_sessions[session_id]
            
            result = self.redis_client.delete(f"chatbot_session:{session_id}")
            return result > 0
        except Exception as e:
            logger.error(f"Error deleting session {session_id}: {e}")
            return False