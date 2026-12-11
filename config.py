import os
from pathlib import Path

class Config:
    """Configuration settings for AskFileAI"""
    
    OLLAMA_BASE_URL = "http://localhost:11434"
    LLM_MODEL = "qwen2.5:7b"  
    EMBEDDING_MODEL = "nomic-embed-text"
    
    CHUNK_SIZE = 1000
    CHUNK_OVERLAP = 200
    
    CHROMA_DB_DIR = "./data/chroma_db"
    COLLECTION_NAME = "file_documents"
    
    TOP_K_RESULTS = 4
    # How many chunks to fetch from the vector store before LLM re-ranking
    # trims them down to TOP_K_RESULTS. Must be larger than TOP_K_RESULTS
    # for re-ranking to actually filter anything.
    RERANK_CANDIDATES = 15

    Path(CHROMA_DB_DIR).mkdir(parents=True, exist_ok=True)


