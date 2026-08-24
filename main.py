import sys
import os

# Add the root directory to the python path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.retrieval.retriever import VectorRetriever
from src.generation.generator import RAGGenerator

def main():
    print("==================================================")
    print("      Welcome to Qora - Local RAG Chatbot!        ")
    print("==================================================")
    print("[*] Initializing system...")
    
    # Initialize the Retriever (Connecting to ChromaDB)
    try:
        retriever = VectorRetriever(k=10) # Grab 10 chunks initially
        if not retriever.vectorstore:
            print("\n[!] Please run '.\\ingest.ps1' to build your database first.")
            return
    except Exception as e:
        print(f"\n[!] Error initializing Retriever: {e}")
        return

    # Initialize the Reranker (Cross-Encoder)
    try:
        from src.reranking.cross_encoder import LocalReranker
        reranker = LocalReranker(top_n=3) # Filter down to the best 3 chunks
    except Exception as e:
        print(f"\n[!] Error initializing Reranker: {e}")
        return

    # Initialize the Generator (Connecting to Ollama)
    try:
        generator = RAGGenerator(model_name="llama3")
    except Exception as e:
        print(f"\n[!] Error initializing Generator: {e}")
        print("[!] Ensure Ollama is installed and running on your machine.")
        return
        
    print("\n[+] System Ready! Type 'exit' or 'quit' to close.")
    print("--------------------------------------------------")
    
    while True:
        # 1. Get user query
        query = input("\n👤 You: ")
        
        if query.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
            
        if not query.strip():
            continue
            
        # 2. Retrieve relevant chunks (Fast Vector Search)
        print("🔍 Searching documents (Vector Search)...")
        chunks = retriever.retrieve(query)
        
        if chunks:
            print(f"✅ Found {len(chunks)} potential chunks.")
            
            # 3. Rerank the chunks (Deep Semantic Scoring)
            print("⚖️ Reranking chunks (Cross-Encoder)...")
            chunks = reranker.rerank(query, chunks)
            print(f"✅ Selected the Top {len(chunks)} best chunks.")
        
        # 4. Generate answer
        print("🧠 Generating answer...\n")
        try:
            answer = generator.generate_answer(chunks, query)
            print("🤖 Qora:")
            print(answer)
            print("-" * 50)
        except Exception as e:
            print(f"[!] Error generating answer: {e}")
            print("[!] Please ensure the Ollama app is running in the background.")

if __name__ == "__main__":
    main()
