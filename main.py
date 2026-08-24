import sys
import os

sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from src.retrieval.retriever import VectorRetriever
from src.generation.generator import RAGGenerator

def main():
    print("==================================================")
    print("      Welcome to Qora - Local RAG Chatbot!        ")
    print("==================================================")
    print("[*] Initializing system from central config...")
    
    try:
        retriever = VectorRetriever() # k value is now handled by config
        if not retriever.vectorstore:
            print("\n[!] Please run '.\\ingest.ps1' to build your database first.")
            return
    except Exception as e:
        print(f"\n[!] Error initializing Retriever: {e}")
        return

    try:
        from src.reranking.cross_encoder import LocalReranker
        reranker = LocalReranker() # top_n is now handled by config
    except Exception as e:
        print(f"\n[!] Error initializing Reranker: {e}")
        return

    try:
        generator = RAGGenerator() # model_name is now handled by config
    except Exception as e:
        print(f"\n[!] Error initializing Generator: {e}")
        print("[!] Ensure Ollama is installed and running on your machine.")
        return
        
    print("\n[+] System Ready! Type 'exit' or 'quit' to close.")
    print("--------------------------------------------------")
    
    while True:
        query = input("\n👤 You: ")
        
        if query.lower() in ['exit', 'quit']:
            print("Goodbye!")
            break
            
        if not query.strip():
            continue
            
        print("🔍 Searching documents (Vector Search)...")
        chunks = retriever.retrieve(query)
        
        if chunks:
            print(f"✅ Found {len(chunks)} potential chunks.")
            
            print("⚖️ Reranking chunks (Cross-Encoder)...")
            chunks = reranker.rerank(query, chunks)
            print(f"✅ Selected the Top {len(chunks)} best chunks.")
        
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
