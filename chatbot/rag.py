import json
import os
import shutil
import tempfile
from functools import lru_cache

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter

STORE_DIR = "vectorstores"

splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)

vector_stores = {}


@lru_cache(maxsize=1)
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")


def thread_dir(thread_id):
    return os.path.join(STORE_DIR, thread_id)


def ingest_pdf(file_bytes, thread_id, filename):
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as f:
        f.write(file_bytes)
        path = f.name

    try:
        pages = PyPDFLoader(path).load()
    finally:
        os.remove(path)

    for page in pages:
        page.metadata["source"] = filename

    chunks = splitter.split_documents([page for page in pages if page.page_content.strip()])
    if not chunks:
        raise ValueError(f"Couldn't find any text in {filename}, it might be a scanned pdf")

    vector_store = get_vector_store(thread_id)
    if vector_store is None:
        vector_store = FAISS.from_documents(chunks, get_embeddings())
        vector_stores[thread_id] = vector_store
    else:
        vector_store.add_documents(chunks)
    vector_store.save_local(thread_dir(thread_id))

    document = {"filename": filename, "pages": len(pages), "chunks": len(chunks)}
    documents = get_documents(thread_id) + [document]
    with open(os.path.join(thread_dir(thread_id), "documents.json"), "w") as f:
        json.dump(documents, f)

    return document


def get_vector_store(thread_id):
    if thread_id not in vector_stores and os.path.exists(os.path.join(thread_dir(thread_id), "index.faiss")):
        vector_stores[thread_id] = FAISS.load_local(
            thread_dir(thread_id), get_embeddings(), allow_dangerous_deserialization=True
        )
    return vector_stores.get(thread_id)


def get_retriever(thread_id):
    vector_store = get_vector_store(thread_id)
    if vector_store is None:
        return None
    return vector_store.as_retriever(search_type="similarity", search_kwargs={"k": 4})


def delete_documents(thread_id):
    vector_stores.pop(thread_id, None)
    shutil.rmtree(thread_dir(thread_id), ignore_errors=True)


def get_documents(thread_id):
    path = os.path.join(thread_dir(thread_id), "documents.json")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        return json.load(f)
