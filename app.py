import streamlit as st
import tempfile
import os
from dotenv import load_dotenv

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

from pypdf import PdfReader
from pdf2image import convert_from_path
import pytesseract

# load env
load_dotenv()

# ---- EARLY LOADING PLACEHOLDER (FIX) ------
loader = st.empty()

with loader.container():
    st.info(
        "Initializing AI models and OCR engine.\n\n"
        "First load may take few seconds. Please wait..."
    )
    st.spinner("Loading application...")

# --- PAGE CONFIG -----
st.set_page_config(page_title="PDF Question Answering")
st.title("PDF Question Answering using RAG")

# --------- MODELS -----

@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    return ChatGroq(
        api_key=os.getenv("GROQ_API_KEY"),
        model="llama-3.1-8b-instant",
        temperature=0
    )

embeddings = load_embeddings()
llm = load_llm()

# ----- REMOVE LOADER AFTER MODELS LOAD --
loader.empty()

# - PDF TEXT EXTRACTION --

def extract_text_from_pdf(pdf_path):
    text = ""

    reader = PdfReader(pdf_path)
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + "\n"

    if not text.strip():
        images = convert_from_path(pdf_path)
        for img in images:
            text += pytesseract.image_to_string(img) + "\n"

    return text.strip()

# ----VECTOR STORE ---

def build_vector_store(pdf_bytes):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(pdf_bytes)
        pdf_path = f.name

    text = extract_text_from_pdf(pdf_path)

    if not text:
        return None, 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=400,
        chunk_overlap=40
    )

    chunks = splitter.create_documents([text])

    vector_db = FAISS.from_documents(chunks, embeddings)
    return vector_db, len(chunks)

# ------- UI----

uploaded_file = st.file_uploader("Upload PDF", type="pdf")

if uploaded_file:
    pdf_bytes = uploaded_file.read()

    st.info(
        "Scanned PDFs are supported using OCR "
        "(Tesseract + Poppler on Windows)."
    )

    vector_db, chunk_count = build_vector_store(pdf_bytes)

    if vector_db is None or chunk_count == 0:
        st.error(
            "No readable text could be extracted from this PDF.\n\n"
            "For scanned PDFs, ensure OCR is installed correctly."
        )
        st.stop()

    st.success(f"Document processed successfully ({chunk_count} sections indexed)")

    question = st.text_input("Ask a question")

    if question:
        docs = vector_db.similarity_search(question, k=3)

        if not docs:
            st.error("Not found in document.")
        else:
            context = "\n\n".join(doc.page_content for doc in docs)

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

            try:
                response = llm.invoke(prompt).content
                st.subheader("Answer")
                st.write(response)
            except Exception:
                st.error(
                    "LLM service unavailable (Groq connection error).\n\n"
                    "Please check internet connection or API key."
                )
