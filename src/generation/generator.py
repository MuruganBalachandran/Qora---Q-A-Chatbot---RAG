from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate

class RAGGenerator:
    """
    Handles the generation of answers using a local Ollama LLM.
    Combines the user's query with the retrieved context via a strict prompt template.
    """
    def __init__(self, model_name: str = "llama3"):
        print(f"[*] Initializing local LLM via Ollama: '{model_name}'")
        self.llm = Ollama(model=model_name)
        
        # Define a strict RAG prompt to prevent hallucinations
        prompt_template = """
        You are a helpful and intelligent study assistant. 
        Use ONLY the following pieces of retrieved context to answer the user's question. 
        If you don't know the answer based on the context, just say that you don't know, do not try to make up an answer.
        Keep the answer concise and well-formatted.

        Context:
        {context}

        Question: {question}

        Answer:
        """
        self.prompt = PromptTemplate(
            template=prompt_template,
            input_variables=["context", "question"]
        )

    def generate_answer(self, context_chunks, question: str) -> str:
        """
        Takes the retrieved chunks and the user's question, formats the prompt, 
        and generates an answer using Ollama.
        """
        if not context_chunks:
            return "I couldn't find any relevant information in your documents to answer that."
            
        # Combine all chunk text into a single string
        context_text = "\n\n---\n\n".join([chunk.page_content for chunk in context_chunks])
        
        # Format the prompt
        formatted_prompt = self.prompt.format(context=context_text, question=question)
        
        # Generate and return the response
        response = self.llm.invoke(formatted_prompt)
        return response
