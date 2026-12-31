PDF-RAG-Chatbot/
│
├── ragchatbot.py
├── requirements.txt
└── README.md


# PDF RAG Chatbot

A PDF-based chatbot that allows users to upload PDF documents and ask questions using Retrieval-Augmented Generation (RAG).

## Technologies Used
- Python
- Streamlit
- LangChain
- PDFPlumber
- HuggingFace Embeddings
- FAISS
- Ollama
- Llama 3.2

## How It Works
1. Upload a PDF document.
2. Extract text using PDFPlumber.
3. Split text into smaller chunks.
4. Generate embeddings using HuggingFace.
5. Store embeddings in FAISS.
6. Retrieve relevant chunks based on the question.
7. Generate answers using Llama 3.2 through Ollama.

## Run Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Download the local model:

```bash
ollama pull llama3.2:3b
```

Run the application:

```bash
python -m streamlit run ragchatbot.py
```
