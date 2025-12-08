# data_ingestion.py
import os
from dotenv import load_dotenv
from langchain_community.document_loaders import DirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
# Use the Google Generative AI Embeddings
# from langchain_google_genai import GoogleGenerativeAIEmbeddings 
from langchain_community.embeddings import HuggingFaceEmbeddings

load_dotenv()
CHROMA_PATH = ".chroma"
DATA_PATH = "knowledge_base"
# Specify the embedding model for ingestion
# EMBEDDING_MODEL = GoogleGenerativeAIEmbeddings(model="models/embedding-001") 
EMBEDDING_MODEL = HuggingFaceEmbeddings(
    model_name="all-MiniLM-L6-v2"
)

def load_documents():
    print(f"Loading documents from {DATA_PATH}...")
    loader = DirectoryLoader(DATA_PATH, glob="**/*.txt")
    return loader.load()

def split_text(documents):
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500, chunk_overlap=100, length_function=len
    )
    return text_splitter.split_documents(documents)

def save_to_chroma(chunks):
    # Create a new Chroma database instance
    print(f"Creating vector store at {CHROMA_PATH}...")
    db = Chroma.from_documents(
        chunks,
        EMBEDDING_MODEL,
        persist_directory=CHROMA_PATH # Saving is handled by passing this directory
    )
    print("Ingestion complete. Vector store created at .chroma.")

if __name__ == "__main__":
    # Safety check: Remove old database if it exists
    if os.path.exists(CHROMA_PATH):
        import shutil
        shutil.rmtree(CHROMA_PATH)
        print(f"Removed existing {CHROMA_PATH} folder.")

    documents = load_documents()
    chunks = split_text(documents)
    save_to_chroma(chunks)