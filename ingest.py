from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

VECTOR_DIR = "vector_store"

def ingest_pdf(pdf_path):
    # load pdf file
    loader = PyPDFLoader(pdf_path)
    documents = loader.load()

    # split text into smaller chunks
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = splitter.split_documents(documents)

    # create embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="all-MiniLM-L6-v2"
    )

    # build and save vector store
    vector_db = FAISS.from_documents(chunks, embeddings)
    vector_db.save_local(VECTOR_DIR)

    return len(chunks)
