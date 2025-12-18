from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from pdf2image import convert_from_path
import pytesseract
import os

VECTOR_DIR = "vector_store"

def ingest_pdf(pdf_path):
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    text_available = any(
        doc.page_content and doc.page_content.strip()
        for doc in documents
    )

    if not text_available:
        try:
            images = convert_from_path(pdf_path)
            ocr_text = ""

            for img in images:
                ocr_text += pytesseract.image_to_string(img) + "\n"

            if ocr_text.strip():
                documents = [
                    type(documents[0])(
                        page_content=ocr_text,
                        metadata={"source": os.path.basename(pdf_path)}
                    )
                ]
        except Exception:
            return 0

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )

    chunks = splitter.split_documents(documents)
    if not chunks:
        return 0

    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(VECTOR_DIR)

    return len(chunks)
