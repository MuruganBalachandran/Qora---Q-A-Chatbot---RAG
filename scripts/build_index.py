import sys
import os

# Add the root directory to the python path so we can import our src modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from langchain_community.vectorstores import Chroma

# Import our custom modules
from src.ingestion.loader import load_and_clean_documents
from src.ingestion.chunker import DocumentChunker
from src.embedding.embedder import LocalEmbedder

# Define path to the vector DB
VECTOR_DB_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), "data", "vectordb")

def build_index():
    print("=== Starting RAG Index Building Process ===")
    
    # 1. Load and clean documents
    docs = load_and_clean_documents()
    if not docs:
        print("[!] Indexing aborted: No documents found in data/raw/.")
        return
        
    # 2. Chunk the documents
    chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.split(docs)
    
    if not chunks:
        print("[!] Indexing aborted: Chunking failed.")
        return
        
    # 3. Initialize Embedder
    print("[*] Preparing to generate embeddings...")
    embedder_wrapper = LocalEmbedder()
    
    # 4. Create the Vector Store
    print(f"[*] Building and saving Vector Index in: {VECTOR_DB_DIR}")
    print("[*] Processing embeddings and saving to disk... (this may take a moment)")
    
    # Initialize Chroma. It automatically creates the SQLite DB and saves it to the persist_directory
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedder_wrapper.get_embedder(),
        persist_directory=VECTOR_DB_DIR
    )
    
    print("\n[+] Success! The vector index has been built and saved.")
    print(f"[+] Total chunks securely stored in ChromaDB: {len(chunks)}")
    print("=== Index Building Complete ===")

if __name__ == "__main__":
    build_index()
