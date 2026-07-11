import os
import streamlit as st
from dotenv import load_dotenv

from langchain_groq import ChatGroq
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain.chains.summarize import load_summarize_chain
from langchain.docstore.document import Document
from langchain_community.document_loaders import PyPDFLoader

# ---------- Setup ----------
load_dotenv()
groq_api_key = os.getenv("GROQ_API_KEY")
langchain_api_key = os.getenv("LANGCHAIN_API_KEY")

llm = ChatGroq(
    groq_api_key=groq_api_key,
    model_name="llama-3.3-70b-versatile"
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=100
)

chain = load_summarize_chain(
    llm,
    chain_type="stuff"
)


def summarize_documents(documents):
    """Split docs into chunks and run the stuff-chain summarizer."""
    split_docs = splitter.split_documents(documents)
    return chain.run(split_docs)


# ---------- UI ----------
st.title("AI Text Summarizer with LangChain")
st.write("Summarize long text using LangChain's Stuff Chain and Groq.")

input_mode = st.radio("Choose input method:", ["Paste Text", "Upload Document"])

documents = None

if input_mode == "Paste Text":
    text = st.text_area("Enter your text here:", height=200)
    if st.button("Generate Summary"):
        if not text.strip():
            st.warning("Please enter some text first.")
        else:
            documents = [Document(page_content=text)]

else:  # Upload Document
    uploaded_file = st.file_uploader(
        "Upload a document",
        type=["pdf", "txt"]
    )
    if uploaded_file is not None and st.button("Generate Summary"):
        if uploaded_file.type == "application/pdf":
            temp_path = os.path.join("temp_uploaded.pdf")
            with open(temp_path, "wb") as f:
                f.write(uploaded_file.read())
            loader = PyPDFLoader(temp_path)
            documents = loader.load()
            os.remove(temp_path)
        else:
            file_text = uploaded_file.read().decode("utf-8")
            if not file_text.strip():
                st.warning("The uploaded file is empty.")
            else:
                documents = [Document(page_content=file_text)]

# ---------- Run summarization ----------
if documents:
    with st.spinner("Summarizing..."):
        summary = summarize_documents(documents)
    st.subheader("Summary")
    st.write(summary)