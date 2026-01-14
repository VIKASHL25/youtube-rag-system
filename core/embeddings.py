from langchain_community.embeddings import HuggingFaceBgeEmbeddings
from config import EMBEDDING_MODEL

def get_embed():
    return HuggingFaceBgeEmbeddings(model_name=EMBEDDING_MODEL)