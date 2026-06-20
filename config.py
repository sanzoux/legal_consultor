# config.py
"""
Configuration management for RAG pipeline.
Loads settings from .env file with sensible defaults.
"""

import os
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv

# Load environment variables from .env file
env_path = Path(__file__).parent / ".env"
load_dotenv(env_path)


class Config:
    """
    Centralized configuration for the RAG pipeline.
    
    All settings can be overridden via .env file.
    """
    
    # ============================================================
    # Ollama Configuration (Remote Server)
    # ============================================================
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "localhost")
    OLLAMA_PORT = int(os.getenv("OLLAMA_PORT", "11434"))
    
    @classmethod
    def get_ollama_base_url(cls) -> str:
        """Get the Ollama server base URL."""
        return f"http://{cls.OLLAMA_HOST}:{cls.OLLAMA_PORT}"
    
    @classmethod
    def get_ollama_host_port(cls) -> str:
        """Get Ollama host:port as a string."""
        return f"{cls.OLLAMA_HOST}:{cls.OLLAMA_PORT}"
    
    # ============================================================
    # Embedding Models
    # ============================================================
    # Default model (used if NOMIC_MODEL or QWEN_MODEL not specified)
    EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "qwen3-embedding:latest")
    
    # Specific model overrides
    NOMIC_MODEL = os.getenv("NOMIC_MODEL", "nomic-embed-text-v2-moe:latest")
    QWEN_MODEL = os.getenv("QWEN_MODEL", "qwen3-embedding:latest")
    
    @classmethod
    def get_model_name(cls, embedder_type: str) -> str:
        """Get the model name for a specific embedder type."""
        if embedder_type == "nomic":
            return cls.NOMIC_MODEL
        elif embedder_type == "qwen":
            return cls.QWEN_MODEL
        else:
            return cls.EMBEDDING_MODEL
    
    # ============================================================
    # Qdrant Configuration (Remote Server)
    # ============================================================
    QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT = int(os.getenv("QDRANT_PORT", "6333"))
    COLLECTION_NAME = os.getenv("COLLECTION_NAME", "legal_documents")
    
    @classmethod
    def get_qdrant_base_url(cls) -> str:
        """Get the Qdrant server base URL."""
        return f"http://{cls.QDRANT_HOST}:{cls.QDRANT_PORT}"
    
    @classmethod
    def get_collection_name(cls, embedder_type: Optional[str] = None) -> str:
        """
        Get collection name based on embedder type.
        
        Args:
            embedder_type: "nomic" or "qwen" (optional)
            
        Returns:
            Collection name with embedder suffix if specified
        """
        if embedder_type:
            return f"{cls.COLLECTION_NAME}_{embedder_type}"
        return cls.COLLECTION_NAME
    
    # ============================================================
    # Embedding Configuration
    # ============================================================
    BATCH_SIZE = int(os.getenv("BATCH_SIZE", "50"))
    USE_TRUNCATION = os.getenv("USE_TRUNCATION", "true").lower() == "true"
    SHOW_PROGRESS = os.getenv("SHOW_PROGRESS", "true").lower() == "true"
    
    # ============================================================
    # Paths
    # ============================================================
    DATA_DIR = Path(os.getenv("DATA_DIR", "data"))
    CHUNKS_DIR = DATA_DIR / "chunks"
    MARKDOWN_DIR = DATA_DIR / "markdown"
    
    # ============================================================
    # Utility Methods
    # ============================================================
    
    @classmethod
    def print_config(cls):
        """Print current configuration for debugging."""
        print("\n" + "=" * 70)
        print("📋 Current Configuration")
        print("=" * 70)
        
        print("\n🔹 Ollama Configuration:")
        print(f"   Host: {cls.OLLAMA_HOST}")
        print(f"   Port: {cls.OLLAMA_PORT}")
        print(f"   Base URL: {cls.get_ollama_base_url()}")
        
        print("\n🔹 Embedding Models:")
        print(f"   Default: {cls.EMBEDDING_MODEL}")
        print(f"   Nomic: {cls.NOMIC_MODEL}")
        print(f"   Qwen: {cls.QWEN_MODEL}")
        
        print("\n🔹 Qdrant Configuration:")
        print(f"   Host: {cls.QDRANT_HOST}")
        print(f"   Port: {cls.QDRANT_PORT}")
        print(f"   Base URL: {cls.get_qdrant_base_url()}")
        print(f"   Collection: {cls.COLLECTION_NAME}")
        
        print("\n🔹 Embedding Settings:")
        print(f"   Batch Size: {cls.BATCH_SIZE}")
        print(f"   Use Truncation: {cls.USE_TRUNCATION}")
        print(f"   Show Progress: {cls.SHOW_PROGRESS}")
        
        print("\n🔹 Paths:")
        print(f"   Data Directory: {cls.DATA_DIR}")
        print(f"   Chunks Directory: {cls.CHUNKS_DIR}")
        print(f"   Markdown Directory: {cls.MARKDOWN_DIR}")
        
        print("\n🔹 Connection Test:")
        cls.test_connections()
        
        print("=" * 70 + "\n")
    
    @classmethod
    def test_connections(cls):
        """Test connections to Ollama and Qdrant."""
        try:
            import requests
        except ImportError:
            print("   ⚠️  requests module not installed")
            print("      Install with: pip install requests")
            print("      Skipping connection tests...")
            return
        
        # Test Ollama
        try:
            response = requests.get(f"{cls.get_ollama_base_url()}/api/tags", timeout=5)
            if response.status_code == 200:
                models = response.json().get("models", [])
                model_names = [m.get("name") for m in models]
                print(f"   ✅ Ollama: Connected ({len(models)} models available)")
                if model_names:
                    print(f"      Models: {', '.join(model_names[:5])}")
            else:
                print(f"   ❌ Ollama: Connection failed (status: {response.status_code})")
        except requests.exceptions.ConnectionError:
            print(f"   ❌ Ollama: Cannot connect to {cls.get_ollama_base_url()}")
            print("      Make sure Ollama is running and accessible")
        except Exception as e:
            print(f"   ❌ Ollama: Connection error - {str(e)[:50]}...")
        
        # Test Qdrant
        try:
            response = requests.get(f"{cls.get_qdrant_base_url()}/collections", timeout=5)
            if response.status_code == 200:
                collections = response.json().get("result", {}).get("collections", [])
                print(f"   ✅ Qdrant: Connected ({len(collections)} collections)")
            else:
                print(f"   ❌ Qdrant: Connection failed (status: {response.status_code})")
        except requests.exceptions.ConnectionError:
            print(f"   ❌ Qdrant: Cannot connect to {cls.get_qdrant_base_url()}")
            print("      Make sure Qdrant is running and accessible")
        except Exception as e:
            print(f"   ❌ Qdrant: Connection error - {str(e)[:50]}...")


# Factory function for creating embedders
def create_embedder(embedder_type: str = "nomic"):
    """
    Factory function to create an embedder based on configuration.
    
    Args:
        embedder_type: "nomic" or "qwen"
    
    Returns:
        Configured embedder instance
    """
    if embedder_type == "nomic":
        from embedders.nomic_embedder import NomicEmbedder
        return NomicEmbedder(
            ollama_host=Config.OLLAMA_HOST,
            ollama_port=Config.OLLAMA_PORT,
            batch_size=Config.BATCH_SIZE,
            show_progress=Config.SHOW_PROGRESS,
            use_truncation=Config.USE_TRUNCATION,
        )
    elif embedder_type == "qwen":
        from embedders.qwen_embedder import QwenEmbedder
        return QwenEmbedder(
            ollama_host=Config.OLLAMA_HOST,
            ollama_port=Config.OLLAMA_PORT,
            batch_size=Config.BATCH_SIZE,
            show_progress=Config.SHOW_PROGRESS,
            use_truncation=Config.USE_TRUNCATION,
        )
    else:
        raise ValueError(f"Unknown embedder type: {embedder_type}")


# Test the configuration
if __name__ == "__main__":
    Config.print_config()