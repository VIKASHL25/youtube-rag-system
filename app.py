import streamlit as st
from streamlit_mic_recorder import mic_recorder

from core.loaders import load_content
from core.splitter import split_doc
from core.embeddings import get_embed
from core.vectorstore import create_vstore
from core.llm import get_llm

from chains.summaryy import generate_summary
from chains.rag import create_rag_chain

from voice.stt import speech_text
from voice.tts import text_speech

st.set_page_config(page_title="Chat With AI", page_icon="💎", layout="wide")

# Custom CSS for UI Colors and alignment
st.markdown("""
    <style>
    .stChatMessage {
        border-radius: 10px;
        padding: 10px;
        margin-bottom: 10px;
    }
    .voice-query-container {
        background-color: #e1f5fe;
        border-left: 5px solid #0288d1;
        padding: 15px;
        border-radius: 10px;
        color: #01579b;
        margin: 10px 0;
    }
    /* Aligning the mic button container */
    div[data-testid="column"] {
        display: flex;
        align-items: flex-end;
    }
    </style>
    """, unsafe_allow_html=True)

st.title("⚡IntelFlow: Conversational Content Intelligence")
st.caption("Summarize and chat with YouTube videos or web content")

with st.sidebar:
    st.header("Configuration")
    groq_api_key = st.text_input("Groq API Key", type="password")
    st.markdown(
        " **Don't have a Groq API key?** \n"
        "[ Get your Groq API key here](https://console.groq.com/keys)",
        unsafe_allow_html=True
    )
    language=st.selectbox("Summary Language", ["English", "Hindi", "Kannada", "Telugu", "Tamil", "Malayalam"])

url=st.text_input("Enter Youtube or Web URL")

if st.button("Generate Summary"):
    if not groq_api_key:
        st.error("Groq API Key is required")
        st.stop()
    
    if not url:
        st.error("Please enter a URL")
        st.stop()
    
    with st.spinner("Processing..."):
        docs=load_content(url)
        chunks=split_doc(docs)
        
        embedd=get_embed()
        vectorstore=create_vstore(chunks, embedd)
        
        llm=get_llm(groq_api_key)
        
        st.session_state.summary=generate_summary(llm, chunks, language)
        st.session_state.rag=create_rag_chain(llm, vectorstore)
        st.session_state.messages=[]

# Persistent Summary Section
if "summary" in st.session_state:
    st.subheader("Summary Generated")
    st.info(st.session_state.summary)
    st.download_button(
        label="⬇Download Summary",
        data=st.session_state.summary,
        file_name="summary.txt"
    )

# Chat Section
if 'rag' in st.session_state:
    st.divider()
    
    # Display Chat History
    for msg in st.session_state.messages:
        with st.chat_message(msg["role"]):
            st.write(msg["content"])
            if "audio" in msg:
                st.audio(msg["audio"])

    # UI for Inputs (Mic beside Chat)
    input_col, mic_col=st.columns([9, 1])
    
    with mic_col:
        # Icon-only mic recorder
        audio=mic_recorder(
            start_prompt="🎙️", 
            stop_prompt="🛑", 
            key="mic"
        )
    
    with input_col:
        type_input=st.chat_input("Ask something about the content")
    
    current_query=None
    is_voice=False

    # Process Voice Input
    if audio and (st.session_state.get('last_audio_id') != audio['id']):
        st.session_state.last_audio_id = audio['id']
        with open("query.wav", "wb") as f:
            f.write(audio["bytes"])
        current_query=speech_text("query.wav")
        is_voice=True

    # Process Text Input
    if type_input:
        current_query=type_input
        is_voice=False

    # Execute Logic
    if current_query:
        if is_voice:
            st.markdown(f'<div class="voice-query-container">🎙️ <b>Voice Query:</b> {current_query}</div>', unsafe_allow_html=True)

        st.session_state.messages.append({"role": "user", "content": current_query})

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                response=st.session_state.rag.invoke(current_query)
                st.write(response)
                
                audio_file=text_speech(response)
                st.audio(audio_file)
                
                st.session_state.messages.append({
                    "role":"assistant", 
                    "content":response, 
                    "audio":audio_file
                })
                st.rerun()