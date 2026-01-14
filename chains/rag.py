from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser
from config import TOP_K


def create_rag_chain(llm, vectorstore):

    retriever=vectorstore.as_retriever(
        search_kwargs={"k": TOP_K}
    )

    prompt=ChatPromptTemplate.from_template(
        "Use the following context to answer the question.\n\n"
        "Context:\n{context}\n\n"
        "Question:\n{question}"
    )

    rag_chain=(
        {
            "context": retriever,
            "question": RunnablePassthrough()
        }
        |prompt|llm|StrOutputParser()
    )

    return rag_chain
