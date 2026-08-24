import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from langchain_community.vectorstores import Chroma
from src.embedding.embedder import LocalEmbedder
from config import settings

class VectorRetriever:
    """
    Handles the semantic search process against the ChromaDB.
    Takes a natural language query, embeds it, and returns the most relevant document chunks.
    """
    def __init__(self, k: int = settings.RETRIEVER_K):
        self.k = k
        self.embedder_wrapper = LocalEmbedder()
        
        # Connect to the existing Chroma database on disk
        if not os.path.exists(settings.VECTOR_DB_DIR) or not os.listdir(settings.VECTOR_DB_DIR):
            print(f"[!] Warning: No vector database found at {settings.VECTOR_DB_DIR}.")
            print("    Please run the ingestion pipeline (ingest.ps1) first.")
            self.vectorstore = None
        else:
            self.vectorstore = Chroma(
                persist_directory=settings.VECTOR_DB_DIR,
                embedding_function=self.embedder_wrapper.get_embedder()
            )
            # Create a retriever interface that returns top K results
            self.retriever = self.vectorstore.as_retriever(search_kwargs={"k": self.k})

    def retrieve(self, query: str):
        """
        Searches the vector database for chunks relevant to the query.
        """
        if not self.vectorstore:
            print("[!] Cannot retrieve: Vector DB is missing.")
            return []
            
        print(f"\n[*] Searching database for: '{query}'")
        docs = self.retriever.invoke(query)
        return docs
