from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager
import logging
import asyncio
import time
from datetime import datetime

from app.config import settings
from app.api.chat import router as chat_router
from app.models import HealthCheck

# Setup logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Global variables for app state
app_start_time = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    """App lifespan management"""
    global app_start_time
    app_start_time = time.time()
    
    logger.info("Starting Vinfast Chatbot API...")
    
    # Initialize vector stores
    from app.core.chatbot import VinfastChatBot
    try:
        logger.info("Initializing vector stores...")
        await VinfastChatBot.initialize_vector_stores()
        logger.info("Vector stores initialized successfully")
    except Exception as e:
        logger.error(f"Failed to initialize vector stores: {str(e)}")
        raise
    
    # Initialize background tasks
    cleanup_task = asyncio.create_task(cleanup_sessions_periodically())
    
    yield
    
    # Cleanup
    cleanup_task.cancel()
    logger.info("Shutting down Vinfast Chatbot API...")

async def cleanup_sessions_periodically():
    """Background task to cleanup expired sessions"""
    from app.core.memory_manager import SessionMemoryManager
    
    memory_manager = SessionMemoryManager(settings.REDIS_HOST, settings.SESSION_TIMEOUT)
    
    while True:
        try:
            await asyncio.sleep(300)  # Run every 5 minutes
            # Implement cleanup logic here if needed
            logger.info("Running session cleanup...")
        except asyncio.CancelledError:
            break
        except Exception as e:
            logger.error(f"Error in cleanup task: {e}")

# Create FastAPI app
app = FastAPI(
    title="Vinfast Chatbot API",
    description="AI-powered travel assistant for Vinfast with Vietnamese support",
    version="1.0.0",
    lifespan=lifespan
)

# CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Configure this properly for production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(chat_router)

@app.get("/", tags=["root"])
async def root():
    """Root endpoint"""
    return {
        "message": "Vinfast Chatbot API",
        "version": "1.0.0",
        "docs": "/docs",
        "status": "running"
    }

@app.get("/health", response_model=HealthCheck, tags=["health"])
async def health_check():
    """Health check endpoint"""
    global app_start_time
    
    # Check Redis connection
    try:
        from app.core.memory_manager import SessionMemoryManager
        memory_manager = SessionMemoryManager(settings.REDIS_HOST, settings.SESSION_TIMEOUT)
        redis_status = "healthy" if memory_manager.redis_client.ping() else "unhealthy"
    except Exception as e:
        redis_status = f"unhealthy: {str(e)}"
    
    # Check document file
    import os
    document_status = "healthy" if os.path.exists(settings.document_path) else "unhealthy: document not found"
    
    uptime = time.time() - app_start_time if app_start_time else 0
    
    return HealthCheck(
        status="healthy" if redis_status == "healthy" and "healthy" in document_status else "degraded",
        timestamp=datetime.now(),
        services={
            "redis": redis_status,
            "document": document_status,
            "uptime_seconds": f"{uptime:.0f}s"
        }
    )

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Global exception: {str(exc)}", exc_info=True)
    return HTTPException(
        status_code=500,
        detail="Internal server error. Please try again later."
    )

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(
        "app.main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level=settings.log_level.lower()
    )