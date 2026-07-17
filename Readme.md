# Chat with PDF Using Groq

A Retrieval-Augmented Generation application that allows users to upload
a PDF document and ask questions about its contents.

The application extracts text from the uploaded PDF, divides it into
smaller chunks, creates semantic embeddings, retrieves the most relevant
document sections and generates a context-based response using a Groq
large language model.

## Features

- Upload and process PDF documents
- Extract text from multiple PDF pages
- Split document text into overlapping chunks
- Generate local Hugging Face embeddings
- Store document embeddings using FAISS
- Retrieve relevant document sections through semantic search
- Generate answers using Groq-hosted language models
- Maintain question-and-answer history within the Streamlit session
- Select between supported Groq models

## Technology Stack

- Python
- Streamlit
- LangChain
- Groq API
- Hugging Face Sentence Transformers
- FAISS
- PyPDF
- Python Dotenv

## Application Workflow

```text
PDF Upload
    ↓
Text Extraction
    ↓
Text Chunking
    ↓
Hugging Face Embeddings
    ↓
FAISS Vector Store
    ↓
Similarity Search
    ↓
Relevant Document Context
    ↓
Groq Language Model
    ↓
Generated Answer
```

## Project Structure

```text
chat-with-pdf-groq/
├── app.py
├── requirements.txt
├── README.md
├── .gitignore
├── .env.example
└── assets/
    └── app-screenshot.png
```

## Installation

### 1. Clone the repository

```bash
git clone https://github.com/Jyoti-Rautela/chat-with-pdf-groq.git
cd chat-with-pdf-groq
```

### 2. Create a virtual environment

```bash
python -m venv .venv
```

Activate it on Windows:

```bash
.venv\Scripts\activate
```

### 3. Install the dependencies

```bash
pip install -r requirements.txt
```

### 4. Configure the Groq API key

Create a `.env` file inside the project folder:

```env
GROQ_API_KEY=your_actual_groq_api_key
```

The `.env` file is excluded from Git and must not be uploaded.

### 5. Run the application

```bash
streamlit run app.py
```

## Screenshot

![Chat with PDF application](assets/app-screenshot.png)

## Data Privacy

- API keys are loaded through environment variables.
- The `.env` file is excluded from version control.
- Uploaded PDF files are processed during the active application session.
- Uploaded documents are not committed to the repository.
- Generated vector-store files are excluded from Git.

Users should avoid uploading confidential documents to publicly hosted
demonstration applications.

## Current Limitations

- Supports one PDF at a time
- Works best with text-based PDFs
- Does not perform OCR on scanned documents
- Chat history lasts only for the active Streamlit session
- Retrieved answers do not currently display source page numbers

## Future Improvements

- Multiple-PDF support
- Source citations with page numbers
- Streaming responses
- Persistent conversation history
- Document summarization
- Hybrid semantic and keyword retrieval
- Retrieval-quality evaluation
- Docker deployment

## Author

Made by Jyoti