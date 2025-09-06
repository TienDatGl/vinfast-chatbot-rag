import hashlib
import threading
import time
from typing import Optional, Dict, Any
import logging

logger = logging.getLogger(__name__)

class ResponseCache:
    """Thread-safe response cache with expiration"""
    
    def __init__(self, max_size: int = 100, expiry_seconds: int = 3600):
        self.cache: Dict[str, str] = {}
        self.timestamps: Dict[str, float] = {}
        self.max_size = max_size
        self.expiry_seconds = expiry_seconds
        self._lock = threading.Lock()
    
    def _generate_key(self, question: str, context: str = "") -> str:
        """Generate cache key from question and context"""
        content = f"{question.lower().strip()}{context}"
        return hashlib.md5(content.encode()).hexdigest()
    
    def get(self, question: str, context: str = "") -> Optional[str]:
        """Get cached response if available and not expired"""
        with self._lock:
            key = self._generate_key(question, context)
            if key in self.cache:
                if time.time() - self.timestamps[key] < self.expiry_seconds:
                    logger.info("Cache hit for question")
                    return self.cache[key]
                else:
                    # Remove expired entry
                    del self.cache[key]
                    del self.timestamps[key]
            return None
    
    def set(self, question: str, response: str, context: str = ""):
        """Cache response"""
        with self._lock:
            key = self._generate_key(question, context)
            
            # Remove oldest entries if cache is full
            if len(self.cache) >= self.max_size:
                oldest_key = min(self.timestamps.keys(), key=lambda k: self.timestamps[k])
                del self.cache[oldest_key]
                del self.timestamps[oldest_key]
            
            self.cache[key] = response
            self.timestamps[key] = time.time()
    
    def clear(self):
        """Clear all cache"""
        with self._lock:
            self.cache.clear()
            self.timestamps.clear()
    
    def size(self) -> int:
        """Get cache size"""
        with self._lock:
            return len(self.cache)