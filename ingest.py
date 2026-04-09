"""
ingest.py — Run this FIRST to load documents into ChromaDB

Usage:
    python3 ingest.py
"""

import os
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.embeddings import SentenceTransformerEmbeddings

DOCS_DIR    = "data/docs"
VECTOR_DIR  = "vectorstore"
EMBED_MODEL = "all-MiniLM-L6-v2"

def ingest():
    print("Loading documents...")

    pdf_loader = DirectoryLoader(DOCS_DIR, glob="**/*.pdf", loader_cls=PyPDFLoader)
    txt_loader = DirectoryLoader(DOCS_DIR, glob="**/*.txt", loader_cls=TextLoader)

    docs = pdf_loader.load() + txt_loader.load()
    print(f"  Loaded {len(docs)} document pages")

    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=150,
        separators=["\n\n", "\n", ". ", " "]
    )
    chunks = splitter.split_documents(docs)
    print(f"  Split into {len(chunks)} chunks")

    print("Creating embeddings (first run may take ~1 min)...")
    embeddings = SentenceTransformerEmbeddings(model_name=EMBED_MODEL)

    print("Storing in ChromaDB...")
    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        persist_directory=VECTOR_DIR
    )
    vectorstore.persist()
    print(f"Done! Vectorstore saved to ./{VECTOR_DIR}")

if __name__ == "__main__":
    ingest()
