import os
import tempfile

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

retrievers = {}
documents = {}


def ingest_pdf(file_bytes, thread_id, filename):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(file_bytes)
        path = f.name

    try:
        pages = PyPDFLoader(path).load()
    finally:
        os.remove(path)

    chunks = splitter.split_documents(pages)
    vector_store = FAISS.from_documents(chunks, embeddings)

    retrievers[thread_id] = vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})
    documents[thread_id] = {"filename": filename, "pages": len(pages), "chunks": len(chunks)}

    return documents[thread_id]


def get_retriever(thread_id):
    return retrievers.get(thread_id)


def get_document(thread_id):
    return documents.get(thread_id)
