from langchain_core.prompts import ChatPromptTemplate

def generate_summary(llm, docs, language: str):
    """
    LangChain 1.2.3 compliant summarization
    """

    text = "\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template(
        """
        You are an expert summarizer.

        Summarize the following content in {language}.
        Use:
        - Headings
        - Bullet points
        - Clear structure
        - Conclusion

        Content:
        {text}
        """
    )

    messages=prompt.format_messages(
        language=language,
        text=text
    )

    response=llm.invoke(messages)

    return response.content
