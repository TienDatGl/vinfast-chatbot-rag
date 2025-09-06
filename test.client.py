import requests
import json
import time
from typing import Dict, Any

class ChatbotTestClient:
    """Test client for the Vinfast Chatbot API"""
    
    def __init__(self, base_url: str = "http://localhost:8000"):
        self.base_url = base_url
        self.session = requests.Session()
    
    def test_health(self) -> Dict[str, Any]:
        """Test health endpoint"""
        print("🔍 Testing health endpoint...")
        response = self.session.get(f"{self.base_url}/health")
        result = response.json()
        print(f"Health Status: {result['status']}")
        return result
    
    def test_available_models(self) -> Dict[str, Any]:
        """Test available models endpoint"""
        print("\n🔍 Testing available models...")
        response = self.session.get(f"{self.base_url}/chat/models")
        result = response.json()
        print(f"Available models: {list(result['available_models'].keys())}")
        print(f"Default model: {result['default_model']}")
        return result
    
    def test_chat_conversation(self, embedding_model: str = "multilingual") -> str:
        """Test a complete conversation"""
        print(f"\n🔍 Testing chat conversation with model: {embedding_model}")
        
        # Test questions
        questions = [
            "Xin chào! Tôi là Đạt, tôi quan tâm tới các dòng xe điện VinFast.",
            "Xe VF 6 có những phiên bản nào và giá tầm bao nhiêu?",
            "So sánh VF 6 và VF 7 giúp tôi về phạm vi hoạt động và số chỗ ngồi.",
            "Bảo hành pin của VinFast thường là bao lâu?",
            "Thông tin cá nhân của tôi là gì và tôi đã hỏi gì trước đó? Hãy trả lời rồi tiếp tục tư vấn cho tôi về xe điện VinFast."
        ]
        
        session_id = None
        
        for i, question in enumerate(questions, 1):
            print(f"\n📝 Câu hỏi {i}: {question}")
            
            payload = {
                "message": question,
                "embedding_model": embedding_model
            }
            
            if session_id:
                payload["session_id"] = session_id
            
            start_time = time.time()
            response = self.session.post(f"{self.base_url}/chat/", json=payload)
            elapsed_time = time.time() - start_time
            
            if response.status_code == 200:
                result = response.json()
                session_id = result["session_id"]
                
                print(f"✅ Trả lời ({elapsed_time:.2f}s, cached: {result.get('cached', False)}):")
                print(f"   {result['response']}...")
                print(f"   Session ID: {session_id}")
            else:
                print(f"❌ Error: {response.status_code} - {response.text}")
        
        return session_id
    
    def test_session_info(self, session_id: str):
        """Test session info endpoint"""
        print(f"\n🔍 Testing session info for: {session_id}")
        
        response = self.session.get(f"{self.base_url}/chat/session/{session_id}/info")
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Session Info:")
            print(f"   Messages: {result['message_count']}")
            print(f"   Model: {result['embedding_model']}")
            print(f"   Created: {result['created_at']}")
        else:
            print(f"❌ Error: {response.status_code} - {response.text}")
    
    def test_conversation_history(self, session_id: str):
        """Test conversation history endpoint"""
        print(f"\n🔍 Testing conversation history for: {session_id}")
        
        response = self.session.get(f"{self.base_url}/chat/session/{session_id}/history")
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Conversation History:")
            print(f"   Total messages: {result['total_messages']}")
            for i, msg in enumerate(result['messages'][-3:], 1):  # Show last 3
                print(f"   {i}. Q: {msg['question'][:50]}...")
                print(f"      A: {msg['response'][:50]}...")
        else:
            print(f"❌ Error: {response.status_code} - {response.text}")
    
    def test_stats(self):
        """Test stats endpoint"""
        print(f"\n🔍 Testing chatbot stats...")
        
        response = self.session.get(f"{self.base_url}/chat/stats")
        if response.status_code == 200:
            result = response.json()
            print(f"✅ Chatbot Stats:")
            print(f"   Initialized: {result['initialized']}")
            print(f"   Total sessions: {result['total_sessions']}")
            print(f"   Cache size: {result['cache_size']}")
        else:
            print(f"❌ Error: {response.status_code} - {response.text}")
    
    def test_delete_session(self, session_id: str):
        """Test session deletion"""
        print(f"\n🔍 Testing session deletion for: {session_id}")
        
        response = self.session.delete(f"{self.base_url}/chat/session/{session_id}")
        if response.status_code == 200:
            result = response.json()
            print(f"✅ {result['message']}")
        else:
            print(f"❌ Error: {response.status_code} - {response.text}")
    
    def run_full_test(self):
        """Run complete test suite"""
        print("🚀 Starting comprehensive Toronto Chatbot API tests...\n")
        
        try:
            # Health check
            self.test_health()
            
            # Available models
            self.test_available_models()
            
            # Test conversation with different models
            session_ids = []
            for model in ["multilingual"]:
                try:
                    session_id = self.test_chat_conversation(model)
                    if session_id:
                        session_ids.append(session_id)
                except Exception as e:
                    print(f"❌ Error testing model {model}: {e}")
            
            # Test session operations
            if session_ids:
                session_id = session_ids[0]
                self.test_session_info(session_id)
                self.test_conversation_history(session_id)
                
                # Stats
                self.test_stats()
                
                # Cleanup
                self.test_delete_session(session_id)
            
            print("\n✅ All tests completed!")
            
        except Exception as e:
            print(f"\n❌ Test suite failed: {e}")

if __name__ == "__main__":
    client = ChatbotTestClient()
    client.run_full_test()