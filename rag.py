import os
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# load environment variables
load_dotenv()

VECTOR_DIR = "vector_store"

# load embedding model
embeddings = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

# load LLM
llm = ChatGroq(
    model="llama-3.1-8b-instant",
    temperature=0
)

def answer_question(question, k=3):
    # check if vector store exists
    if not os.path.exists(VECTOR_DIR):
        return "Upload a PDF first.", []

    # load vector store
    vector_db = FAISS.load_local(
        VECTOR_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    # retrieve relevant chunks
    docs = vector_db.similarity_search(question, k=k)

    if not docs:
        return "Not found in document.", []

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
Answer the question using only the information given below.
Do not add anything outside the document.
Keep the original structure of the content.
If the answer is not present, reply exactly with:
Not found in document.

Context:
{context}

Question:
{question}
"""

    response = llm.invoke(prompt).content

    # remove duplicate source names
    sources = list(set(d.metadata.get("source", "PDF") for d in docs))

    return response, sources
