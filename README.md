![Python](https://img.shields.io/badge/Python-3.10+-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Frontend-red)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-orange)
![RAG](https://img.shields.io/badge/RAG-Architecture-purple)

# Lightweight LLM fine-tuning / retrieval-augmented QA for ERP manuals

## Overview
This project implements a **Retrieval-Augmented Generation (RAG)** system that allows users to upload a PDF document and ask natural language questions about its content.

The system retrieves relevant information from the uploaded PDF using vector similarity search and generates accurate answers using a cloud-based **Large Language Model (LLM)**.  
If the answer is not present in the document, the system responds with **"Not found in document"**, preventing hallucinations.

---

## Features
- Upload PDF documents
- Ask questions in natural language
- Semantic search using embeddings
- Answers generated using an LLM
- Strict document-based answering (no hallucination)
- Streamlit-based single-page application
- Secure API key handling using environment variables

---

## Tech Stack
- Python
- Streamlit (Application UI)
- Sentence-Transformers (Embeddings)
- FAISS (Vector Database)
- Groq LLM API
- PyPDF (PDF text extraction)

---

## System Flow

```text
┌──────────────────────────┐
│ User Interface           │
│ (Streamlit App)          │
│ - Upload PDF             │
│ - Enter Question         │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ PDF Storage              │
│ (data/)                  │
│ - Uploaded PDF file      │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Ingestion Process        │
│ (ingest.py)              │
│ - Text extraction        │
│ - Chunk creation         │
│ - Embedding generation   │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Vector Store             │
│ (FAISS Index)            │
│ - Stored embeddings      │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Query Processing         │
│ (rag.py)                 │
│ - Question embedding     │
│ - Similarity search      │
│ - Context retrieval      │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ LLM Answer Generation    │
│ (Groq LLM API)           │
│ - Context-based answer   │
│ - No hallucination       │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Response to User         │
│ - Answer text            │
│ - Source PDF             │
└──────────────────────────┘
```

## How the Program Works (Internal Flow)

To ensure fast and accurate question answering, the system follows a structured ingestion and retrieval pipeline based on **temporary storage** and **vector indexing**.

### 1. Temporary File Handling
- When a user uploads a PDF via the Streamlit interface, the file is temporarily stored in the `data/` directory.
- Any previously uploaded PDF is automatically removed or replaced, ensuring only one active document is processed at a time.
- This prevents stale data and guarantees consistent results.

### 2. Text Extraction and Chunking
- The uploaded PDF is parsed using **PyPDF** to extract text content.
- The extracted text is split into small, overlapping chunks.
- Chunking improves retrieval accuracy and reduces the LLM context size.

### 3. Embedding and Vector Store Creation
- Each text chunk is converted into a numerical embedding using a **Sentence-Transformer** model.
- The embeddings are stored in a **FAISS vector index**, located in the `vector_store/` directory.
- The vector store functions as a temporary cache for fast similarity search.

### 4. Fast Retrieval During Questioning
- When a user submits a question:
  - The question is converted into an embedding.
  - FAISS performs a nearest-neighbor similarity search on the vector index.
  - Only the most relevant document chunks are retrieved.
- This design makes subsequent queries significantly faster after the initial ingestion.

### 5. LLM-Based Answer Generation
- Retrieved document chunks are passed as contextual input to the **Groq LLM API**.
- The LLM generates an answer strictly based on the provided context.
- If no relevant information is found, the system returns **"Not found in document"**.

### 6. Automatic Cleanup and Re-ingestion
- When a new PDF is uploaded:
  - Existing temporary files and the FAISS index are cleared.
  - A fresh ingestion pipeline is triggered.
- This ensures accuracy, performance, and isolation between documents.

---

## Why Temporary Storage Improves Performance

- Eliminates the need to re-process PDFs for every query  
- Enables fast vector-based similarity search  
- Reduces unnecessary LLM invocations  
- Keeps memory usage predictable and controlled  
- Improves overall scalability and responsiveness  


## Project Structure
```text
LLM_PROJECT/
│── app.py              # Streamlit application
│── ingest.py           # PDF ingestion & embedding
│── rag.py              # Retrieval & answer generation
│── requirements.txt    # Dependencies
│── README.md
│── data/               # Uploaded PDFs
│── vector_store/       # FAISS index (auto-generated)
```

**Notes**

venv/ is excluded due to size

.env is excluded for security reasons

Uploaded PDFs and vector store files are not submitted

These files are regenerated automatically at runtime

## How to Run the Project
**Step 1**: Open Project in VS Code

Open the project folder in Visual Studio Code

**Step 2**: Setup Virtual Environment
```powershell
python -m venv venv
venv\Scripts\activate
```
**Step 3**: Install Dependencies
```powershell
pip install -r requirements.txt
```
**Step 4**: Configure Environment Variables

Create a file named .env in the project root
```text
GROQ_API_KEY=your_api_key_here
```
**Step 5**: Run the Application
```powershell
streamlit run app.py
```
-Keep the terminal running while using the application

-Accessing the Application

**step 6**:Open your browser and visit:
```text
http://localhost:8501
```

## Usage

1. Upload a PDF document.
2. Wait until the message **“Document processed successfully”** appears.
3. Ask questions related to the uploaded document.
4. The first query may take a few seconds to process.
5. Subsequent queries will respond faster.

> **Note:** Uploading a new PDF will automatically replace the previously uploaded document.


## Fine-Tuning Decision

Although fine-tuning was listed as an optional task, this project adopts a **Retrieval-Augmented Generation (RAG)** approach instead.

### Reason for Not Using Fine-Tuning

- PDF and document data change frequently.
- Fine-tuning requires large, well-labeled datasets.
- Fine-tuning involves higher compute and ongoing maintenance costs.
- Updating a fine-tuned model for new or changed documents is inefficient.
## Industry Practice

Modern document-based Q&A systems prefer **Retrieval-Augmented Generation (RAG)** because it provides:

- Lower operational cost  
- Faster content and knowledge updates  
- Better traceability of answers to source documents  
- Easier long-term maintenance  

## Security and Best Practices

- API keys are never hardcoded in the source code.  
- Sensitive values are stored in a `.env` file.  
- The `.env` file is excluded from version control.  
- The `venv/` directory is excluded to ensure portability.  
- Project dependencies are managed using `requirements.txt`.  

## Why RAG Instead of Fine-Tuning?

- Source documents may change frequently.  
- RAG enables instant knowledge updates without retraining.  
- No model retraining is required when documents are modified.  
- RAG is widely adopted in real-world, production-grade systems.  

## Conclusion

This project demonstrates a clean and practical implementation of a PDF-based **Retrieval-Augmented Generation (RAG)** system using modern NLP techniques.  
It follows industry best practices for security, scalability, and reproducibility, while delivering an intuitive and efficient user experience.