# PDF RAG Assistant

An intelligent PDF Question Answering application built using Retrieval-Augmented Generation (RAG). It allows users to upload PDF documents and ask questions based on their content.

## Live Demo

**Try the application here:**  
[PDF RAG Assistant – Streamlit App](https://pdf-rag-assistant-czy6rjfoy8cdmkrbvhemqb.streamlit.app/)

Upload a PDF and ask questions about its contents using AI-powered document retrieval and question answering.

## Features

- PDF document upload and text extraction
- OCR support for scanned PDF pages using Tesseract
- Image preprocessing to improve OCR quality
- Text chunking for efficient document processing
- Semantic search using Hugging Face embeddings
- Hybrid retrieval using BM25 and vector search
- Reciprocal Rank Fusion (RRF) for combining search results
- Context-aware question answering using Groq LLM
- Follow-up question support
- Page-level source references
- Retrieved document inspection for debugging

## Tech Stack

- **Programming Language:** Python
- **Frontend:** Streamlit
- **LLM:** Groq
- **Embeddings:** Sentence Transformers
- **Vector Database:** ChromaDB
- **Retrieval:** BM25 and semantic vector search
- **PDF Processing:** PyMuPDF
- **OCR:** Tesseract and Pytesseract
- **Libraries:** LangChain, Pillow

## Project Structure

```text
RAG PDF PROJECT/
│
├── app.py
├── RAG_Project.ipynb
├── requirements.txt
├── README.md
├── .gitignore
└── .env (local only, not uploaded)
```

## Installation and Setup

1. Clone the repository:

   ```bash
   git clone YOUR_GITHUB_REPOSITORY_URL
   ```

2. Navigate to the project folder:

   ```bash
   cd RAG-PDF-Assistant
   ```

3. Create a virtual environment:

   ```bash
   python -m venv .venv
   ```

4. Activate the environment on Windows:

   ```powershell
   .\.venv\Scripts\Activate.ps1
   ```

5. Install dependencies:

   ```bash
   pip install -r requirements.txt
   ```

6. Configure your Groq API key using an environment variable.

7. Run the application:

   ```bash
   streamlit run app.py
   ```

## Future Enhancements

- Improved table extraction from scanned PDFs
- Image and diagram understanding
- Multi-PDF question answering
- Retrieval evaluation and reranking
- Downloadable answer reports
- Cloud deployment

## Author

**Sathvika Maneepu**
