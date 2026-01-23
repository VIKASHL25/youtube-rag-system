from langchain_core.prompts import ChatPromptTemplate

def generate_summary(llm, docs, language: str):


    text="\n\n".join(doc.page_content for doc in docs)

    prompt = ChatPromptTemplate.from_template(
    """
    Role: You are a Senior Intelligence Analyst and Communications Expert.
    
    Task: Distill the provided content into a high-impact executive summary in {language}.
    
    Requirements:
    - Narrative Synthesis: Don't just list facts; connect the dots to explain the 'why' behind the content.
    - Architectural Clarity: Use professional markdown headings and tiered bullet points for readability.
    - Key Insights: Identify the most critical takeaways or strategic implications.
    - Final Synthesis: Conclude with a definitive summary statement that encapsulates the core message.

    Content for Analysis:
    {text}
    """
)

    messages=prompt.format_messages(
        language=language,
        text=text
    )

    response=llm.invoke(messages)

    return response.content
