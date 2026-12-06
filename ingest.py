from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

from config import (
    EMBEDDING_MODEL,
    CHUNK_SIZE,
    CHUNK_OVERLAP,
    VECTOR_STORE_PATH,
    DOCUMENTS_PATH,
)

from utils.document_loader import load_document


def load_all_documents():
    documents = []

    document_folder = Path(DOCUMENTS_PATH)

    supported_extensions = {".pdf", ".docx", ".txt"}

    for file_path in document_folder.iterdir():

        if file_path.is_file() and file_path.suffix.lower() in supported_extensions:

            print(f"Loading: {file_path.name}")

            loaded_documents = load_document(str(file_path))

            documents.extend(loaded_documents)

    return documents


def split_documents(documents):

    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ". ", " ", ""],
    )

    chunks = text_splitter.split_documents(documents)

    return chunks


def create_vector_store(chunks):

    print("\nLoading embedding model...")

    embeddings = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL
    )

    print("Creating embeddings and FAISS vector database...")

    vector_store = FAISS.from_documents(
        chunks,
        embeddings
    )

    vector_store.save_local(VECTOR_STORE_PATH)

    return vector_store


def main():

    print("\n========== DOCUMENT INGESTION ==========\n")

    documents = load_all_documents()

    if not documents:
        print("No supported documents found.")
        return

    print(f"\nLoaded {len(documents)} document section(s).")

    chunks = split_documents(documents)

    print(f"Created {len(chunks)} text chunks.")

    for i, chunk in enumerate(chunks[:3], start=1):

        print(f"\n--- CHUNK {i} ---")
        print(chunk.page_content)

        print("\nMetadata:")
        print(chunk.metadata)

    create_vector_store(chunks)

    print("\n========================================")
    print("Vector database created successfully!")
    print("========================================\n")


if __name__ == "__main__":
    main()