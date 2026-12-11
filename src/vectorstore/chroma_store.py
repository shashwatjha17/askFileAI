import chromadb
from chromadb.config import Settings
from typing import List, Dict, Optional
import uuid


class ChromaVectorStore:
    """Vector store using ChromaDB"""

    def __init__(self, persist_directory: str, collection_name: str):
        self.persist_directory = persist_directory
        self.collection_name = collection_name

        self.client = chromadb.PersistentClient(
            path=persist_directory,
            settings=Settings(anonymized_telemetry=False)
        )

        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"}
        )

    def add_documents(self, chunks: List[Dict], embeddings: List[List[float]]):
        """Add document chunks with embeddings to vector store"""
        if not chunks:
            return
        ids = [str(uuid.uuid4()) for _ in chunks]
        documents = [chunk["text"] for chunk in chunks]
        metadatas = [chunk["metadata"] for chunk in chunks]

        self.collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )

    def count(self, where: Optional[Dict] = None) -> int:
        """Number of stored chunks, optionally only those matching `where`."""
        if where is None:
            return self.collection.count()
        return len(self.collection.get(where=where, include=[])["ids"])

    def delete(self, where: Dict):
        """Delete every chunk whose metadata matches `where`."""
        self.collection.delete(where=where)

    def similarity_search(
        self,
        query_embedding: List[float],
        k: int = 4,
        where: Optional[Dict] = None,
    ) -> List[Dict]:
        """Search for similar documents, optionally restricted by metadata."""
        # Asking Chroma for more results than exist errors on some versions.
        available = self.count(where)
        if available == 0:
            return []

        query_args = {
            "query_embeddings": [query_embedding],
            "n_results": min(k, available),
        }
        if where is not None:
            query_args["where"] = where
        results = self.collection.query(**query_args)

        # Format results
        formatted_results = []
        if results['documents'] and len(results['documents']) > 0:
            for i, doc in enumerate(results['documents'][0]):
                formatted_results.append({
                    "text": doc,
                    "metadata": results['metadatas'][0][i] if results['metadatas'] else {},
                    "distance": results['distances'][0][i] if results['distances'] else 0
                })

        return formatted_results

    def clear_collection(self):
        """Clear all documents from collection"""
        self.client.delete_collection(self.collection_name)
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"}
        )
