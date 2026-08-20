import sys
import os

# Add the root directory to the python path so we can import our src modules
sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.ingestion.loader import load_and_clean_documents
from src.ingestion.chunker import DocumentChunker
from src.embedding.embedder import LocalEmbedder

def test_embedding():
    print("=== Testing Embedding Pipeline ===")
    
    # 1. Load and clean documents
    docs = load_and_clean_documents()
    if not docs:
        print("[!] Aborted: No documents found in data/raw/.")
        return
        
    # 2. Chunk the documents
    chunker = DocumentChunker(chunk_size=1000, chunk_overlap=200)
    chunks = chunker.split(docs)
    
    if not chunks:
        print("[!] Aborted: Chunking failed.")
        return
        
    # 3. Initialize Embedder
    print("[*] Preparing to generate embeddings using HuggingFace 'all-MiniLM-L6-v2'...")
    embedder_wrapper = LocalEmbedder()
    embedder = embedder_wrapper.get_embedder()
    
    # 4. Test embedding on the first chunk
    print("\n[*] Testing embedding generation on the first chunk...")
    first_chunk_text = chunks[0].page_content
    
    # Generate the vector for the first chunk
    vector = embedder.embed_query(first_chunk_text)
    
    print("\n[+] Success! The chunk was successfully converted to a vector.")
    print(f"[+] Vector dimensions (size of the array): {len(vector)}")
    print(f"[+] First 5 numbers of the vector: {vector[:5]}")
    print("\n=== Embedding Pipeline Complete. Ready for Vector DB. ===")

if __name__ == "__main__":
    test_embedding()
