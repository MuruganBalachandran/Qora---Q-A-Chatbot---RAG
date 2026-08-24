import sys
import os

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from langchain_community.vectorstores import Chroma
from src.ingestion.loader import load_and_clean_documents
from src.ingestion.chunker import DocumentChunker
from src.embedding.embedder import LocalEmbedder
from config import settings

def build_index():
    print("=== Starting Qora Index Building Process ===")
    
    docs = load_and_clean_documents()
    if not docs:
        print("[!] Indexing aborted: No documents found.")
        return
        
    # We no longer hardcode sizes, we pull from config/settings.py
    chunker = DocumentChunker()
    chunks = chunker.split(docs)
    
    if not chunks:
        print("[!] Indexing aborted: Chunking failed.")
        return
        
    print("[*] Preparing to generate embeddings...")
    embedder_wrapper = LocalEmbedder()
    
    print(f"[*] Building and saving Vector Index in: {settings.VECTOR_DB_DIR}")
    print("[*] Processing embeddings and saving to disk... (this may take a moment)")
    
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embedder_wrapper.get_embedder(),
        persist_directory=settings.VECTOR_DB_DIR
    )
    
    print("\n[+] Success! The vector index has been built and saved.")
    print(f"[+] Total chunks securely stored in ChromaDB: {len(chunks)}")
    print("=== Index Building Complete ===")

if __name__ == "__main__":
    build_index()
