from langchain_community.llms import Ollama

def main():
    print("--- General Q&A RAG Chatbot ---")
    print("Phase: Initialization & Setup Complete")
    print("No frontend is being used currently; we will build the backend flow first.\n")
    print("Initializing Ollama...")
    
    # Initialize the local LLM using Ollama. 
    # Note: Make sure Ollama is installed on your machine and you have pulled a model.
    # For example: `ollama run llama3`
    llm = Ollama(model="llama3")
    
    print("Ollama initialized successfully.")
    print("Testing basic generation (this might take a moment if the model is loading)...")
    
    try:
        response = llm.invoke("Say 'Hello, I am ready!' if you can read this.")
        print(f"\nResponse from local LLM:\n{response}")
    except Exception as e:
        print(f"\n[ERROR] Failed to connect to Ollama. Details:\n{e}")
        print("\nPlease ensure:")
        print("1. Ollama is installed (https://ollama.com/)")
        print("2. The Ollama app/service is currently running.")
        print("3. You have pulled the 'llama3' model (run 'ollama pull llama3' in terminal).")

if __name__ == "__main__":
    main()
