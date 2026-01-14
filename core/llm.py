from langchain_groq import ChatGroq
from config import LLM_MODEL

def get_llm(groq_api_key:str):
    return ChatGroq(groq_api_key=groq_api_key,model_name=LLM_MODEL,temperature=0.7)