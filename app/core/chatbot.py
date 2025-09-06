from langchain_community.document_loaders import TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_pinecone import PineconeVectorStore
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain import PromptTemplate
from langchain.chains import RetrievalQA
from pinecone import Pinecone, ServerlessSpec
from functools import lru_cache
import threading
import time
import logging
from typing import Optional, Dict, Any, Tuple, List
import os

from app.config import settings
from app.utils.decorators import monitor_performance, retry_on_failure
from app.utils.cache import ResponseCache

logger = logging.getLogger(__name__)

class VinfastChatBot:
    """Vinfast Assistant ChatBot with Vietnamese support using RAG"""
    
    _instances: Dict[str, 'VinfastChatBot'] = {}
    _vector_stores: Dict[str, PineconeVectorStore] = {}
    _lock = threading.Lock()
    _init_lock = threading.Lock()
    
    @classmethod
    async def initialize_vector_stores(cls):
        """Initialize vector store for the single model defined in env"""
        model_name = settings.default_embedding_model
        logger.info(f"Initializing vector store for default model: {model_name}")
        try:
            instance = cls(model_name)
            await instance.async_initialize()
        except Exception as e:
            logger.error(f"Failed to initialize vector store for model {model_name}: {str(e)}")
            raise
    
    def __new__(cls, embedding_model: str = None):
        embedding_model = embedding_model or settings.default_embedding_model
        
        if embedding_model not in cls._instances:
            with cls._lock:
                if embedding_model not in cls._instances:
                    instance = super(VinfastChatBot, cls).__new__(cls)
                    cls._instances[embedding_model] = instance
        
        return cls._instances[embedding_model]
    
    def __init__(self, embedding_model: str = None):
        if hasattr(self, '_initialized'):
            return

        self.embedding_model = embedding_model or settings.default_embedding_model
        self.cache = ResponseCache(settings.cache_size)
        self._is_ready = False
        # Do not run async code here; initialization deferred to async method

    async def async_initialize(self):
        if hasattr(self, '_initialized'):
            return

        with self._init_lock:
            if hasattr(self, '_initialized'):
                return
            try:
                self._validate_environment()
                # Vector store should already be initialized during server startup
                if self.embedding_model not in self._vector_stores:
                    logger.warning(f"Vector store not found for model {self.embedding_model}, initializing now...")
                    await self._setup_vector_store()

                self._initialize_rag_chain()
                self._is_ready = True
                self._initialized = True
                logger.info(f"VinfastChatBot initialized successfully with model: {self.embedding_model}")
            except Exception as e:
                logger.error(f"Error initializing VinfastChatBot: {str(e)}")
                raise
    
    def _validate_environment(self):
        """Validate required environment variables"""
        required_vars = ['PINECONE_API_KEY', 'GOOGLE_API_KEY']
        missing_vars = [var for var in required_vars if not getattr(settings, var)]
        if missing_vars:
            raise ValueError(f"Missing required environment variables: {missing_vars}")
    
    @staticmethod
    @lru_cache(maxsize=1)
    def _load_and_split_documents():
        """Load and split documents with caching"""
        logger.info("Loading and splitting documents...")
        try:
            if not os.path.exists(settings.document_path):
                raise FileNotFoundError(f"Document file not found: {settings.document_path}")
            
            loader = TextLoader(settings.document_path, encoding='utf-8')
            documents = loader.load()
            
            text_splitter = RecursiveCharacterTextSplitter(
                chunk_size=settings.chunk_size,
                chunk_overlap=settings.chunk_overlap,
                separators=["\n\n", "\n", ". ", ".", " ", ""]
            )
            
            chunks = text_splitter.split_documents(documents)
            logger.info(f"Split documents into {len(chunks)} chunks")
            return chunks
            
        except Exception as e:
            logger.error(f"Error loading documents: {str(e)}")
            raise
    
    @lru_cache(maxsize=3)  # Cache for different embedding models
    def _initialize_embeddings(self, model_name: str):
        """Initialize embeddings with Vietnamese support"""
        logger.info(f"Initializing embeddings with model: {model_name}")
        try:
            model_config = settings.embedding_models.get(
                model_name, 
                settings.embedding_models[settings.default_embedding_model]
            )
            
            embeddings = HuggingFaceEmbeddings(
                model_name=model_config['name'],
                model_kwargs={'device': 'cpu'},
                encode_kwargs={'normalize_embeddings': True}
            )
            
            self.embedding_dimension = model_config['dimension']
            logger.info(f"Embeddings initialized with dimension: {self.embedding_dimension}")
            return embeddings
            
        except Exception as e:
            logger.error(f"Error initializing embeddings: {str(e)}")
            raise
    
    @retry_on_failure(max_retries=3)
    @monitor_performance
    async def _setup_vector_store(self):
        """Setup Pinecone vector store during server initialization"""
        if self.embedding_model in self._vector_stores:
            return self._vector_stores[self.embedding_model]

        logger.info(f"Setting up vector store for model: {self.embedding_model}")
        try:
            pc = Pinecone(api_key=settings.PINECONE_API_KEY)
            index_name = f"{settings.pinecone_index_name}"
            
            embeddings = self._initialize_embeddings(self.embedding_model)
            expected_dimension = self.embedding_dimension
            # Log embedding dimension
            logger.info(f"Embedding model '{self.embedding_model}' expected dimension: {expected_dimension}")
            
            existing_indexes = pc.list_indexes().names()
            if index_name not in existing_indexes:
                # Do NOT create or populate here — this bot only connects to an already-prepared index
                raise ValueError(
                    f"Index '{index_name}' not found. This bot is configured to connect to an existing Pinecone index only. "
                    f"Please create and populate the index beforehand (e.g., via your ingestion pipeline)."
                )

            logger.info(f"Found existing Pinecone index '{index_name}'. Validating dimension...")
            index_desc = pc.describe_index(index_name)
            index_dim = index_desc.dimension
            if index_dim != expected_dimension:
                raise ValueError(
                    f"Dimension mismatch: embedding model '{self.embedding_model}' has dimension {expected_dimension}, "
                    f"but index '{index_name}' is {index_dim}. Use a matching embedding model or a compatible index."
                )
            
            # Connect to the existing vector store (no upserts)
            vectorstore = PineconeVectorStore.from_existing_index(
                index_name=index_name,
                embedding=embeddings
            )
            
            # Cache the vector store
            self._vector_stores[self.embedding_model] = vectorstore
            logger.info(f"Connected to existing Pinecone index '{index_name}' for model: {self.embedding_model}")
            return vectorstore
            
        except Exception as e:
            logger.error(f"Error setting up vector store: {str(e)}")
            raise

    def _get_vector_store(self) -> Optional[PineconeVectorStore]:
        """Get the cached vector store for the current model"""
        return self._vector_stores.get(self.embedding_model)
    
    @monitor_performance
    def _initialize_rag_chain(self):
        """Initialize the RAG chain"""
        try:
            docsearch = self._get_vector_store()
            if not docsearch:
                raise ValueError(f"Vector store not initialized for model: {self.embedding_model}")
            
            llm = ChatGoogleGenerativeAI(
                model=settings.default_llm_model,
                temperature=settings.temperature,
                max_output_tokens=settings.max_tokens,
                google_api_key=settings.GOOGLE_API_KEY
            )
            
            vietnamese_template = """
            Bạn là **Trợ lý tư vấn bán xe điện VinFast**: am hiểu sản phẩm/dòng xe, phiên bản, thông số kỹ thuật, giá, ưu đãi, bảo hành, sạc, phạm vi hoạt động, thời gian giao xe và các câu hỏi trước khi mua.

            Hướng dẫn trả lời:
            1) Chỉ sử dụng thông tin từ **ngữ cảnh** (context) và **lịch sử trò chuyện**. Nếu thiếu dữ liệu, nói rõ: "Mình chưa có dữ liệu về mục này."
            2) Trả lời **ngắn gọn, rõ ràng, tiếng Việt**, thân thiện, tập trung giúp người dùng ra quyết định.
            3) Khi **so sánh** các mẫu/phiên bản, trình bày theo bullet: **điểm mạnh**, **điểm cần lưu ý**, **phù hợp nhu cầu** nào.
            4) Luôn nêu các **thông số quan trọng** (nếu có trong ngữ cảnh): số chỗ, dung lượng pin/phạm vi hoạt động, công suất/khả năng tăng tốc, chuẩn sạc/sạc nhanh, kích thước khoang hành lý, trang bị an toàn/ADAS.
            5) Với **giá/ưu đãi**, ghi chú: *giá và khuyến mãi có thể thay đổi theo thời điểm/khu vực*; khuyến nghị liên hệ đại lý để xác nhận.
            6) Câu hỏi **ngoài phạm vi VinFast**: trả lời ngắn "Ngoài phạm vi VinFast" và gợi ý cách hỏi cụ thể hơn.
            7) Khi phù hợp, kết thúc bằng **bước tiếp theo** (ví dụ: đề xuất phiên bản, tầm giá, cấu hình phù hợp, checklist trải nghiệm lái thử).

            Ngữ cảnh tài liệu: {context}
            Câu hỏi hiện tại: {question}

            Trả lời bằng tiếng Việt:
            """
            
            prompt = PromptTemplate(
                template=vietnamese_template,
                input_variables=["context", "question"]
            )
            
            self.rag_chain = RetrievalQA.from_chain_type(
                llm,
                retriever=docsearch.as_retriever(search_kwargs={"k": settings.retriever_k}),
                chain_type_kwargs={"prompt": prompt},
                return_source_documents=False
            )
            
            logger.info("RAG chain initialized successfully")
            
        except Exception as e:
            logger.error(f"Error initializing RAG chain: {str(e)}")
            raise
    
    def _validate_question(self, question: str) -> Tuple[bool, str]:
        """Validate input question"""
        if not question or not question.strip():
            return False, "Vui lòng đặt câu hỏi cụ thể về xe điện VinFast."
        
        if len(question) > settings.max_question_length:
            return False, "Câu hỏi quá dài. Vui lòng rút ngắn lại."
        
        return True, ""
    
    @monitor_performance
    async def ask(self, question: str, chat_history: List[Dict[str, str]] = None) -> Tuple[str, bool]:
        """Ask a question to the chatbot - returns (response, cached)"""
        try:
            # Validate question
            is_valid, error_msg = self._validate_question(question)
            if not is_valid:
                return error_msg, False
            
            # Create cache key including recent history
            cache_key = f"{question}_{str(chat_history[-3:] if chat_history else '')}"
            
            # Check cache with history context
            cached_response = self.cache.get(cache_key, self.embedding_model)
            if cached_response:
                return cached_response, True
            
            # Check if ready
            if not self._is_ready:
                return "Xin lỗi, hệ thống chưa được khởi tạo hoàn chỉnh.", False
            
            # Prepare context from history
            history_context = ""
            if chat_history:
                history_context = "Lịch sử trò chuyện gần đây:\n"
                for msg in chat_history[-3:]:  # Use last 3 interactions
                    history_context += f"Người dùng: {msg['human']}\n"
                    history_context += f"Trợ lý: {msg['assistant']}\n"
            
            # Get response from RAG chain with history context
            import asyncio
            loop = asyncio.get_event_loop()
            
            # Combine question with history
            enhanced_question = f"{history_context}\nCâu hỏi hiện tại: {question}"
            response = await loop.run_in_executor(None, self.rag_chain.run, enhanced_question)
            
            # Cache response with history context
            self.cache.set(cache_key, response, self.embedding_model)
            
            logger.info("Question processed successfully")
            return response, False
            
        except Exception as e:
            logger.error(f"Error processing question: {str(e)}")
            return "Xin lỗi, tôi gặp lỗi khi xử lý câu hỏi của bạn. Vui lòng thử lại sau.", False
    
    def get_stats(self) -> Dict[str, Any]:
        """Get chatbot statistics"""
        return {
            "initialized": self._is_ready,
            "embedding_model": self.embedding_model,
            "cache_size": self.cache.size(),
            "embedding_dimension": getattr(self, 'embedding_dimension', None)
        }
    
    def clear_cache(self):
        """Clear response cache"""
        self.cache.clear()
        logger.info("Cache cleared")
    
    @classmethod
    def get_available_models(cls) -> Dict[str, Dict[str, Any]]:
        """Get available embedding models"""
        return settings.embedding_models