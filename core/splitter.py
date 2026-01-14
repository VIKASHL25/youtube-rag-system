from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import CHUNK_OVERLAP,CHUNK_SIZE

def split_doc(docs):
    splitter=RecursiveCharacterTextSplitter(chunk_size=CHUNK_SIZE,chunk_overlap=CHUNK_OVERLAP)
    return splitter.split_documents(docs)