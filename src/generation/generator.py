import sys
import os
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))

from langchain_community.llms import Ollama
from langchain.prompts import PromptTemplate
from config import settings
from config import prompts

class RAGGenerator:
    """
    Handles the generation of answers using a local Ollama LLM.
    Combines the user's query with the retrieved context via a strict prompt template.
    """
    def __init__(self, model_name: str = settings.GENERATION_MODEL):
        print(f"[*] Initializing local LLM via Ollama: '{model_name}'")
        self.llm = Ollama(model=model_name)
        
        self.prompt = PromptTemplate(
            template=prompts.RAG_PROMPT_TEMPLATE,
            input_variables=["context", "question"]
        )

    def generate_answer(self, context_chunks, question: str) -> str:
        if not context_chunks:
            return "I couldn't find any relevant information in your documents to answer that."
            
        context_text = "\n\n---\n\n".join([chunk.page_content for chunk in context_chunks])
        formatted_prompt = self.prompt.format(context=context_text, question=question)
        response = self.llm.invoke(formatted_prompt)
        return response
