from langchain_community.vectorstores import FAISS

def create_vstore(docs,embedd):
    return FAISS.from_documents(docs,embedd)
