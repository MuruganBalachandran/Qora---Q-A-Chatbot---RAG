# General Q&A RAG Chatbot

A local, completely private Retrieval-Augmented Generation (RAG) chatbot designed to ingest study materials and answer questions based on them.

## Tech Stack & Architecture Decisions

This project is built using a carefully selected stack designed for local inference, privacy, and ease of development. Here is the rationale behind each choice:

### 1. Framework: LangChain
**Why LangChain over LlamaIndex or Custom Code?**
- **Flexibility:** LangChain is a highly modular and general-purpose framework for LLM orchestration. While LlamaIndex is highly specialized for RAG, LangChain gives us finer control over the entire chain (prompting, retrieval, memory, output parsing).
- **Ecosystem:** It has a massive ecosystem of community integrations, making it trivial to swap out vector stores, LLMs, or document loaders in the future.

### 2. Large Language Model (LLM): Ollama (Local)
**Why Ollama over OpenAI (GPT-4) or Google (Gemini)?**
- **100% Privacy:** Your study materials and queries never leave your local machine.
- **Zero Cost:** No API keys or usage fees.
- **Ease of Use:** Ollama makes running complex open-weight models (like Llama 3, Mistral, or Phi-3) locally as easy as running a Docker container.

### 3. Vector Database: ChromaDB
**Why ChromaDB over FAISS, Pinecone, or Qdrant?**
- **Local & Persistent:** Unlike Pinecone (which requires a cloud account) and FAISS (which is primarily an in-memory library and requires manual file saving/loading), ChromaDB acts as an embedded database that seamlessly saves to a local directory out-of-the-box.
- **Developer Experience:** It integrates perfectly with LangChain and requires zero external servers or background processes to run locally.

### 4. Embeddings: Sentence-Transformers (HuggingFace)
**Why HuggingFace embeddings over OpenAI/Ollama embeddings?**
- **Speed & Efficiency:** The `sentence-transformers` library (using models like `all-MiniLM-L6-v2`) provides excellent retrieval accuracy while being lightweight enough to run quickly on a standard CPU, without tying up the LLM for embedding tasks.

### 5. Document Ingestion: PyPDF
**Why PyPDF over unstructured.io or others?**
- **Lightweight:** For standard text-based study materials (PDFs), PyPDF is incredibly fast, reliable, and doesn't require heavy system dependencies like Tesseract OCR or Poppler, keeping the initial setup simple.

### 6. Text Splitting (Chunking): Recursive Character Splitter
**Why Recursive Splitting over Fixed-Length or Pure Semantic Chunking?**
- **Context Preservation:** Unlike fixed-length chunking (which might slice a sentence perfectly in half), the recursive splitter intelligently tries to divide text at logical boundaries first (Paragraphs `\n\n` -> Sentences `\n` -> Words ` ` -> Characters `""`). 
- **Efficiency:** While pure semantic chunking is powerful, running an embedding model just to figure out where to split the document is computationally heavy and slow. Recursive splitting is incredibly fast and yields 90% of the quality of semantic chunking for standard study materials.

## Project Flow
Currently, we are building the backend piece by piece:
1. **Initialization:** Project setup and LLM connection test (Current Step).
2. **Ingestion & Splitting:** Loading documents and chunking them.
3. **Embedding & Storing:** Creating the local ChromaDB vector store.
4. **Retrieval & Generation:** The core RAG chain combining context with the LLM.
