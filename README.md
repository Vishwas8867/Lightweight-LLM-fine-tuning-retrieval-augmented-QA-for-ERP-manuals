![Python](https://img.shields.io/badge/Python-3.10%2B-blue)
![Streamlit](https://img.shields.io/badge/Streamlit-Web_App-red)
![RAG](https://img.shields.io/badge/RAG-Retrieval_Augmented_Generation-purple)
![LangChain](https://img.shields.io/badge/LangChain-RAG_Framework-purple)
![FAISS](https://img.shields.io/badge/FAISS-Vector_Search-orange)
![Groq](https://img.shields.io/badge/LLM-Groq_API-black)
![OCR](https://img.shields.io/badge/OCR-Tesseract-green)
![PyPDF](https://img.shields.io/badge/PyPDF-PDF_Parsing-blueviolet)


# Lightweight LLM fine-tuning / retrieval-augmented QA for ERP manuals

### Overview

This project implements a lightweight **Retrieval-Augmented Generation (RAG)** system that enables users to upload PDF documents and ask natural-language questions based strictly on the document content.The system extracts text from both **text-based and scanned PDFs**, converts the content into vector embeddings using a Sentence-Transformer model, and retrieves the most relevant sections using **FAISS similarity search**. Answers are generated using a cloud-hosted **Large Language Model (LLM)** with strict context grounding.If the answer is not present in the uploaded document, the system explicitly returns: **“Not found in document.”** This design prevents hallucinations and ensures all responses are traceable to the source PDF.

### Features

- Upload and process PDF documents through a Streamlit web interface  
- Supports both **text-based PDFs** and **scanned PDFs** using OCR (Tesseract)  
- Automatic text extraction and intelligent chunking of document content  
- Semantic search using **Sentence-Transformer embeddings**  
- Fast similarity-based retrieval using **FAISS vector search**  
- Context-grounded answer generation using a **Groq-hosted LLM**  
- Strict hallucination prevention — answers are generated only from retrieved document context
- Optional persistent FAISS storage for offline ingestion and querying  
- Secure API key handling using environment variables (`.env`)  
- Basic unit tests for ingestion and retrieval logic

### Tech Stack 

- Python 3.10+
- Streamlit
- LangChain
- Groq LLM API (llama-3.1-8b-instant)
- Sentence-Transformers (all-MiniLM-L6-v2)
- FAISS (CPU)
- PyPDF
- pdf2image
- pytesseract (Tesseract OCR)
- Pillow
- python-dotenv
- pytest


### System Architecture

1. The user interacts with the system through a **Streamlit-based web interface** to upload PDF documents and enter questions.
2. After upload, the backend extracts text from the PDF using **PyPDF**; if the document is scanned or image-based, **OCR is automatically applied** using **Tesseract OCR** and **Poppler**.
3. The extracted text is split into smaller, overlapping chunks using a **recursive text-splitting strategy** to preserve context.
4. Each text chunk is converted into a vector embedding using a **HuggingFace sentence-transformer model**.
5. The generated embeddings are stored in a **FAISS vector index** to enable fast and efficient similarity-based retrieval.
6. When a user submits a query, the system retrieves the most relevant chunks from the vector store based on semantic similarity.
7. The retrieved document context is passed to a **Groq-hosted Large Language Model (LLM)**, which generates answers strictly grounded in the document content to minimize hallucinations.

### Libraries & Tools Used

- **Streamlit** – Web-based UI for uploading PDFs and asking questions  
- **LangChain** – Framework for building the RAG pipeline and prompt handling  
- **LangChain Community** – FAISS vector store integration  
- **LangChain Text Splitters** – Chunking PDF text for retrieval  
- **FAISS (CPU)** – Vector similarity search for document retrieval  
- **HuggingFace Sentence Transformers** – Text embeddings (`all-MiniLM-L6-v2`)  
- **Groq API (LangChain-Groq)** – Cloud-based LLM inference  
- **PyPDF / pypdf** – Text extraction from PDF documents  
- **pdf2image** – Converts PDF pages to images for OCR  
- **Tesseract OCR** – Extracts text from scanned PDF images  
- **python-dotenv** – Loads environment variables securely  
- **pytest** – Basic testing support


### System flow
```text
┌──────────────────────────┐
│ User Interface           │
│ (Streamlit Web App)      │
│ - Upload PDF             │
│ - Enter Question         │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ PDF Processing           │
│ - PyPDF text extraction  │
│ - OCR fallback (if scan) │
│   (Tesseract + Poppler)  │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Text Chunking            │
│ - Recursive splitter     │
│ - Overlapping chunks     │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Embedding Generation     │
│ - Sentence-Transformer   │
│ - all-MiniLM-L6-v2       │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Vector Store             │
│ - FAISS similarity index │
│ - In-memory / persisted  │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Query Processing         │
│ - Question embedding     │
│ - Top-K similarity search│
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ LLM Answer Generation    │
│ (Groq Cloud LLM API)     │
│ - Context-grounded reply │
│ - No hallucination       │
└────────────┬─────────────┘
             │
             ▼
┌──────────────────────────┐
│ Response to User         │
│ - Final answer text      │
│ - “Not found” fallback   │
└──────────────────────────┘
```

### Project Structure

```text
Lightweight LLM fine-tuning / retrieval-augmented QA for ERP manuals/
│── app.py                # Streamlit application (in-memory RAG)
│── ingest.py             # Offline PDF ingestion and FAISS persistence
│── rag.py                # Query engine for persisted vector store
│── requirements.txt      # Project dependencies
│── README.md             # Project documentation
│
├── vector_store/          # FAISS index (auto-generated, not committed)
├── tests/
│   ├── conftest.py        # Pytest configuration
│   ├── test_ingest.py     # Ingestion unit tests
│   └── test_rag.py        # Retrieval unit tests
│
└── .env                   # Environment variables (excluded from VCS)
```



### How to Run 

#### Step 1: Create and Activate Virtual Environment
```powershell
python -m venv venv
venv\Scripts\activate
```

#### Step  2: Install Python Dependencies
```powershell
pip install -r requirements.txt
```

#### Step 3: Install OCR System Dependencies (Required only for Scanned PDFs not needed for text pdf )

Download and install Install Tesseract OCR  from:
```text
https://github.com/UB-Mannheim/tesseract/wiki
```
Add Tesseract to your system PATH

 

Download Poppler for pdf2image from :

```text
https://github.com/oschwartz10612/poppler-windows/releases
```

### If your PDFs are text-based, OCR installation is optional. 

#### Step 4 :Configure Environment Variables


Create a file named `.env` in the project root directory and add:

```text
GROQ_API_KEY=your_groq_api_key_here
```
Notes:

-The .env file is excluded from version control.

-The application will fail gracefully if the API key is missing or invalid.


#### Step 5 : Run Streamlit Application 


```powershell
streamlit run app.py
```
Keep the terminal running while using the application.

Open your browser and visit:
```powershell
http://localhost:8501
```

## How the Program Works (Internal Flow)

The system follows a structured Retrieval-Augmented Generation (RAG) pipeline to ensure accurate and document-grounded question answering.

1. **PDF Upload & Processing**  
   Users upload a PDF through the Streamlit interface. Text is extracted using standard PDF parsing, with automatic OCR fallback for scanned or image-based PDFs.

2. **Text Chunking**  
   Extracted text is split into small, overlapping chunks to preserve semantic context and improve retrieval accuracy.

3. **Embedding Generation**  
   Each text chunk is converted into a numerical vector embedding using a Sentence-Transformer model.

4. **Vector Storage & Retrieval**  
   Embeddings are stored in a FAISS vector index, enabling fast semantic similarity search during query time.

5. **Query Processing**  
   User questions are embedded and matched against the vector store to retrieve the most relevant document chunks.

6. **Answer Generation**  
   Retrieved chunks are provided as context to a cloud-hosted LLM, which generates answers strictly based on the document content. If no relevant information is found, the system returns **“Not found in document.”**

   
### Usage Guidelines

- Upload only one PDF at a time in the Streamlit interface.
- The first query may take slightly longer due to embedding and retrieval overhead.
- Subsequent queries are faster since embeddings are already indexed.
- If relevant information is not found, the system responds with:**“Not found in document.”**
- For scanned PDFs, ensure OCR dependencies (Tesseract and Poppler) are correctly installed.

### Fine-Tuning Decision

Although fine-tuning was listed as an optional task, this project adopts a **Retrieval-Augmented Generation (RAG)** approach instead.

### Reasons for Not Using Fine-Tuning
- PDF and document data change frequently.
- Fine-tuning requires large, well-labeled datasets.
- Fine-tuning involves higher computational and maintenance costs.
- Updating a fine-tuned model for new or modified documents is inefficient.

### Industry Practice

Modern document-based question-answering systems prefer **Retrieval-Augmented Generation (RAG)** because it offers:

- Lower operational cost
- Faster content and knowledge updates
- Better traceability of answers to source documents
- Easier long-term maintenance

### Security and Best Practices

- API keys are never hardcoded in the source code.
- Sensitive values are stored securely in a `.env` file.
- The `.env` file is excluded from version control.
- The `venv/` directory is excluded to ensure portability.
- Project dependencies are managed using `requirements.txt`.

### Why RAG Instead of Fine-Tuning?

- Source documents may change frequently.
- RAG enables instant knowledge updates without retraining.
- No model retraining is required when documents are modified.
- RAG is widely adopted in real-world, production-grade systems.


### Internet Connectivity Requirement

This project requires an active internet connection to function correctly.

- PDF processing, OCR, embedding generation, and FAISS indexing are performed locally.
- Answer generation relies on the **Groq cloud-based LLM API**.
- The system will not generate answers without internet access, even if a vector store already exists.

### Covered Tests

PDF ingestion returns a valid chunk count

Querying without an existing vector store returns a safe fallback message

### Conclusion
This project implements a lightweight RAG-based PDF question-answering system with OCR support for scanned documents, ensuring accurate and document-grounded responses. The design follows practical industry patterns and is suitable for academic evaluation and demonstrations.