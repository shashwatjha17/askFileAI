from typing import TypedDict, List, Dict, Any

class AgentState(TypedDict):
    """State for LangGraph agent"""
    file_path: str
    file_hash: str      # sha256 of the file's bytes; identifies its chunks in the store
    cached: bool        # True when this exact file is already embedded
    question: str
    file_content: str
    chunks: List[Dict]
    embeddings: List[List[float]]
    retrieved_docs: List[Dict]
    answer: str
    conversation_history: List[Dict]
    error: str


# 
