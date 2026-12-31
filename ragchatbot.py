
import io
import streamlit as st
import pdfplumber

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser


# Streamlit application
st.set_page_config(page_title="My RAG Chatbot")
st.header("My First RAG Chatbot")

# Sidebar
with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader(
        "Upload a PDF file and ask questions",
        type="pdf"
    )


# Extract PDF text
def extract_text(pdf_bytes):

    with pdfplumber.open(io.BytesIO(pdf_bytes)) as pdf:
        text = ""

        for page in pdf.pages:
            text += (page.extract_text() or "") + "\n"

    return text


# Create vector database
@st.cache_resource
def create_vector_store(pdf_bytes):

    text = extract_text(pdf_bytes)

    if not text.strip():
        return None

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", " ", ""],
        chunk_size=1000,
        chunk_overlap=200
    )

    chunks = text_splitter.split_text(text)

    # Generate local embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Store embeddings in FAISS
    vector_store = FAISS.from_texts(
        chunks,
        embeddings
    )

    return vector_store


# Main chatbot
if file is not None:

    pdf_bytes = file.getvalue()

    with st.spinner("Reading PDF and creating database..."):

        vector_store = create_vector_store(pdf_bytes)

    if vector_store is None:

        st.error("No readable text found in this PDF.")

    else:

        st.success("PDF uploaded successfully!")

        # Get user question
        user_question = st.text_input(
            "Type your question here"
        )

        # Retrieve relevant documents
        retriever = vector_store.as_retriever(
            search_type="mmr",
            search_kwargs={"k": 4}
        )

        # Format retrieved documents
        def format_docs(docs):
            return "\n\n".join(
                doc.page_content for doc in docs
            )

        # Local LLM using Ollama
        llm = ChatOllama(
            model="llama3.2:3b",
            temperature=0.3
        )

        # Define prompt
        prompt = PromptTemplate.from_template(
            """
            Answer the question using only the given context.

            If the answer is not present in the context,
            say that the information is not available in the PDF.

            Context:
            {context}

            Question:
            {question}

            Answer:
            """
        )

        # Create RAG chain
        chain = (
            {
                "context": retriever | format_docs,
                "question": RunnablePassthrough()
            }
            | prompt
            | llm
            | StrOutputParser()
        )

        # Generate answer
        if user_question:

            with st.spinner("Generating answer..."):

                response = chain.invoke(user_question)

            st.subheader("Answer:")
            st.write(response)
 
