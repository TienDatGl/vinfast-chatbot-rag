
import os
from dotenv import load_dotenv
from pinecone import Pinecone, ServerlessSpec
from langchain_community.embeddings import HuggingFaceEmbeddings
import time
import sys

# Load environment variables
load_dotenv()

# Configuration
EMBEDDING_MODELS = {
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
    }
}


class PineconeHelper:
    def __init__(self):
        if not os.getenv('PINECONE_API_KEY'):
            raise ValueError("PINECONE_API_KEY not found in environment variables")

        self.pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
        self.index_name = os.getenv('PINECONE_INDEX_NAME')

    def list_indexes(self):
        """List all existing indexes"""
        print("📋 Danh sách indexes hiện có:")
        indexes = self.pc.list_indexes()

        if not indexes.names():
            print("   Không có index nào")
            return []

        for name in indexes.names():
            desc = self.pc.describe_index(name)
            print(f"   - {name}: dimension={desc.dimension}, metric={desc.metric}")

        return indexes.names()

    def check_embedding_dimension(self, model_key='multilingual'):
        """Check actual embedding dimension"""
        print(f"\n🔍 Kiểm tra dimension của model '{model_key}':")

        model_config = EMBEDDING_MODELS.get(model_key)
        if not model_config:
            print(f"❌ Model '{model_key}' không tồn tại")
            return None

        print(f"   Model: {model_config['name']}")
        print(f"   Expected dimension: {model_config['dimension']}")

        try:
            print("   Đang tải model...")
            embeddings = HuggingFaceEmbeddings(
                model_name=model_config['name'],
                model_kwargs={'device': 'cpu'}
            )

            # Test embedding
            test_vector = embeddings.embed_query("test")
            actual_dimension = len(test_vector)

            print(f"   ✅ Actual dimension: {actual_dimension}")

            if actual_dimension == model_config['dimension']:
                print("   ✅ Dimension khớp!")
            else:
                print(f"   ⚠️  Dimension không khớp! Expected: {model_config['dimension']}, Actual: {actual_dimension}")

            return actual_dimension

        except Exception as e:
            print(f"   ❌ Lỗi khi test embedding: {str(e)}")
            return None

    def delete_index(self, index_name=None):
        """Delete an index"""
        if index_name is None:
            index_name = self.index_name

        if index_name not in self.pc.list_indexes().names():
            print(f"❌ Index '{index_name}' không tồn tại")
            return False

        try:
            print(f"🗑️  Đang xóa index '{index_name}'...")
            self.pc.delete_index(index_name)

            # Wait and verify deletion
            for i in range(30):  # Wait up to 30 seconds
                if index_name not in self.pc.list_indexes().names():
                    print("   ✅ Index đã được xóa thành công!")
                    return True
                time.sleep(1)

            print("   ⚠️  Index có thể vẫn đang được xóa...")
            return True

        except Exception as e:
            print(f"   ❌ Lỗi khi xóa index: {str(e)}")
            return False

    def create_index(self, dimension, index_name=None):
        """Create a new index with specified dimension"""
        if index_name is None:
            index_name = self.index_name

        if index_name in self.pc.list_indexes().names():
            print(f"❌ Index '{index_name}' đã tồn tại")
            return False

        try:
            print(f"🆕 Đang tạo index '{index_name}' với dimension {dimension}...")
            self.pc.create_index(
                name=index_name,
                dimension=dimension,
                metric="cosine",
                spec=ServerlessSpec(
                    cloud="aws",
                    region="us-east-1"
                )
            )

            # Wait for index to be ready
            print("   Đang đợi index sẵn sàng...")
            for i in range(60):  # Wait up to 60 seconds
                if index_name in self.pc.list_indexes().names():
                    desc = self.pc.describe_index(index_name)
                    if desc.status.ready:
                        print("   ✅ Index đã được tạo và sẵn sàng!")
                        return True
                time.sleep(1)

            print("   ⚠️  Index đã được tạo nhưng có thể chưa sẵn sàng")
            return True

        except Exception as e:
            print(f"   ❌ Lỗi khi tạo index: {str(e)}")
            return False

    def fix_dimension_mismatch(self, model_key='multilingual'):
        """Fix dimension mismatch by recreating index"""
        print(f"\n🔧 Sửa dimension mismatch cho model '{model_key}':")

        # Get actual dimension
        actual_dimension = self.check_embedding_dimension(model_key)
        if actual_dimension is None:
            print("❌ Không thể xác định dimension của model")
            return False

        # Check current index
        if self.index_name in self.pc.list_indexes().names():
            desc = self.pc.describe_index(self.index_name)
            current_dimension = desc.dimension

            if current_dimension == actual_dimension:
                print(f"✅ Index đã có dimension đúng ({actual_dimension})")
                return True

            print(f"⚠️  Dimension mismatch: Index={current_dimension}, Model={actual_dimension}")

            # Delete old index
            if not self.delete_index():
                return False

            time.sleep(5)  # Extra wait

        # Create new index with correct dimension
        return self.create_index(actual_dimension)

    def diagnose(self):
        """Chẩn đoán toàn bộ hệ thống"""
        print("🏥 CHẨN ĐOÁN HỆ THỐNG PINECONE")
        print("=" * 50)

        # 1. Check API key
        print("\n1️⃣ Kiểm tra API Key:")
        if os.getenv('PINECONE_API_KEY'):
            print("   ✅ PINECONE_API_KEY có trong environment")
        else:
            print("   ❌ PINECONE_API_KEY không tìm thấy")
            return

        # 2. List indexes
        print("\n2️⃣ Kiểm tra indexes:")
        self.list_indexes()

        # 3. Check embedding models
        print("\n3️⃣ Kiểm tra embedding models:")
        for model_key in EMBEDDING_MODELS.keys():
            self.check_embedding_dimension(model_key)

        # 4. Check specific index
        print(f"\n4️⃣ Kiểm tra index '{self.index_name}':")
        if self.index_name in self.pc.list_indexes().names():
            desc = self.pc.describe_index(self.index_name)
            print(f"   Dimension: {desc.dimension}")
            print(f"   Metric: {desc.metric}")
            print(f"   Status: {desc.status.ready}")
        else:
            print("   Index không tồn tại")


def main():
    """Main function with CLI"""
    try:
        helper = PineconeHelper()

        if len(sys.argv) < 2:
            print("🛠️  PINECONE HELPER TOOL")
            print("=" * 30)
            print("\nCách sử dụng:")
            print("  python pinecone_helper.py <command> [options]")
            print("\nCommands:")
            print("  diagnose              - Chẩn đoán toàn bộ hệ thống")
            print("  list                  - Liệt kê tất cả indexes")
            print("  check <model>         - Kiểm tra dimension của model")
            print("  delete [index_name]   - Xóa index")
            print("  create <dimension>    - Tạo index mới")
            print("  fix <model>           - Sửa dimension mismatch")
            print("\nModel options: multilingual, vietnamese, multilingual_large")
            return

        command = sys.argv[1].lower()

        if command == "diagnose":
            helper.diagnose()

        elif command == "list":
            helper.list_indexes()

        elif command == "check":
            model = sys.argv[2] if len(sys.argv) > 2 else 'multilingual'
            helper.check_embedding_dimension(model)

        elif command == "delete":
            index_name = sys.argv[2] if len(sys.argv) > 2 else None
            helper.delete_index(index_name)

        elif command == "create":
            if len(sys.argv) < 3:
                print("❌ Cần chỉ định dimension")
                return
            dimension = int(sys.argv[2])
            helper.create_index(dimension)

        elif command == "fix":
            model = sys.argv[2] if len(sys.argv) > 2 else 'multilingual'
            helper.fix_dimension_mismatch(model)

        else:
            print(f"❌ Command không hợp lệ: {command}")

    except Exception as e:
        print(f"❌ Lỗi: {str(e)}")


if __name__ == "__main__":
    main()