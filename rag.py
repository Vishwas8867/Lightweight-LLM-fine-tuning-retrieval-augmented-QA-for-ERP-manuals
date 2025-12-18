import os
from dotenv import load_dotenv

from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

load_dotenv()

VECTOR_DIR = "vector_store"

embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

llm = ChatGroq(
    api_key=os.getenv("GROQ_API_KEY"),
    model="llama-3.1-8b-instant",
    temperature=0
)

def answer_question(question, k=3):
    if not os.path.exists(VECTOR_DIR):
        return "Upload a PDF first.", []

    vector_db = FAISS.load_local(
        VECTOR_DIR,
        embeddings,
        allow_dangerous_deserialization=True
    )

    docs = vector_db.similarity_search(question, k=k)
    if not docs:
        return "Not found in document.", []

    context = "\n\n".join(doc.page_content for doc in docs)

    prompt = f"""
Answer the question using only the information given below.
Do not add anything outside the document.
If the answer is not present, reply exactly with:
Not found in document.

Context:
{context}

Question:
{question}
"""

    try:
        response = llm.invoke(prompt).content
        return response, []
    except Exception:
        return "LLM service unavailable.", []
