import sys
import os

# Add the root directory to the python path so we can import our src modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_community.vectorstores import Chroma
from src.embedding.embedder import LocalEmbedder

# Define path to the vector DB
VECTOR_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "vectordb")

class VectorRetriever:
    """
    Handles the semantic search process against the ChromaDB.
    Takes a natural language query, embeds it, and returns the most relevant document chunks.
    """
    def __init__(self, k: int = 10):
        """
        Args:
            k: The number of relevant chunks to retrieve. Increased to 10 to cast 
               a wide net for the Cross-Encoder Reranker.
        """
        self.k = k
        self.embedder_wrapper = LocalEmbedder()
        
        # Connect to the existing Chroma database on disk
        if not os.path.exists(VECTOR_DB_DIR) or not os.listdir(VECTOR_DB_DIR):
            print(f"[!] Warning: No vector database found at {VECTOR_DB_DIR}.")
            print("    Please run the ingestion pipeline (ingest.ps1) first.")
            self.vectorstore = None
        else:
            self.vectorstore = Chroma(
                persist_directory=VECTOR_DB_DIR,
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
        # invoke() is the modern LangChain method for retrieving documents
        docs = self.retriever.invoke(query)
        return docs

if __name__ == "__main__":
    # Built-in test script so you can test semantic search straight from the terminal
    print("=== Testing Semantic Retrieval ===")
    
    searcher = VectorRetriever(k=10) 
    test_query = "What is the document about?"
    results = searcher.retrieve(test_query)
    
    if results:
        print(f"\n=== Top {len(results)} Results ===")
        for i, doc in enumerate(results):
            print(f"\n--- Result {i+1} ---")
            print(f"Source: {doc.metadata.get('source', 'Unknown')} (Page {doc.metadata.get('page', '?')})")
            print("Content Snippet:")
            content = doc.page_content.replace('\n', ' ')
            print(content[:250] + "..." if len(content) > 250 else content)
    else:
        print("\n[!] No results found.")
