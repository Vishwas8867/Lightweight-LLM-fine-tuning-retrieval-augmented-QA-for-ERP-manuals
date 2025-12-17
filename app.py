import streamlit as st
import tempfile
import hashlib
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# load environment variables
load_dotenv()

st.set_page_config(page_title="PDF Question Answering")
st.title("PDF Question Answering using RAG")

# load embedding model only once
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

embeddings = load_embeddings()

# load LLM only once
@st.cache_resource
def load_llm():
    return ChatGroq(
        model="llama-3.1-8b-instant",
        temperature=0
    )

llm = load_llm()

# build vector store from uploaded pdf
@st.cache_resource
def build_vector_store(pdf_bytes):
    # save uploaded pdf temporarily
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp_file:
        temp_file.write(pdf_bytes)
        pdf_path = temp_file.name

    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=40
    )
    chunks = splitter.split_documents(documents)

    vector_db = FAISS.from_documents(chunks, embeddings)
    return vector_db, len(chunks)

# file upload section
uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    # store original file name for source display
    st.session_state["source_name"] = uploaded_file.name

    pdf_bytes = uploaded_file.read()

    # hash is used only to detect file change
    pdf_hash = hashlib.md5(pdf_bytes).hexdigest()

    vector_db, chunk_count = build_vector_store(pdf_bytes)

    st.success(f"Document processed successfully ({chunk_count} sections indexed)")

    question = st.text_input("Ask a question")

    if question:
        retrieved_docs = vector_db.similarity_search(question, k=3)

        if not retrieved_docs:
            st.error("Not found in document.")
        else:
            context = "\n\n".join(doc.page_content for doc in retrieved_docs)

            prompt = f"""
Answer the question using only the information given in the context.
Do not add external information.
If the answer is not present, reply exactly with:
Not found in document.

Context:
{context}

Question:
{question}
"""

            response = llm.invoke(prompt).content

            st.subheader("Answer")
            st.write(response)

            st.subheader("Source")
            st.write(st.session_state.get("source_name", "Uploaded PDF"))
