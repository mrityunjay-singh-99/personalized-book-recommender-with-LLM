import os
import time
import pandas as pd
from tqdm import tqdm
from langchain.schema import Document
from langchain_community.vectorstores import Chroma
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from dotenv import load_dotenv
from concurrent.futures import ThreadPoolExecutor
import numpy as np

load_dotenv()

# -------------------------------
# Fast embedding model
# -------------------------------
embedding_model = GoogleGenerativeAIEmbeddings(model="gemini-embedding-001")


# -------------------------------
# Utility: Read CSV in chunks
# -------------------------------
def chunked_dataframe(file_path: str, chunksize: int = 1000):
    for chunk in pd.read_csv(file_path, chunksize=chunksize, low_memory=False):
        yield chunk


# -------------------------------
# Utility: Convert row to text
# -------------------------------
def row_to_text(row: pd.Series, columns: list[str]) -> str:
    return " | ".join(f"{col}: {str(row[col])}" for col in columns if col in row.index)[:1000]  


# -------------------------------
# Embed with retries
# -------------------------------
def embed_with_retries(embedding_model, texts: list[str], max_retries=5, base_delay=5):
    for attempt in range(max_retries):
        try:
            return embedding_model.embed_documents(texts)
        except Exception as e:
            print(f"Embedding error on attempt {attempt + 1}: {e}")
            time.sleep(base_delay * (2 ** attempt))
    raise RuntimeError("Max retries exceeded for embedding.")


# -------------------------------
# Embed a single query
# -------------------------------
def embed_query(query: str) -> np.ndarray:
    """Return embedding vector for a single query string."""
    embedding = embedding_model.embed_query(query)
    return np.array(embedding, dtype="float32")


# -------------------------------
# Chroma Vector Store
# -------------------------------
class ChromaVectorStoreIncremental:
    def __init__(self, persist_dir="./chroma_db", embedding_model=None, collection_name="my_collection"):
        self.embedding_model = embedding_model if embedding_model else globals()["embedding_model"]
        self.persist_dir = persist_dir
        self.collection_name = collection_name

        self.vector_store = Chroma(
            persist_directory=self.persist_dir,
            embedding_function=self.embedding_model,
            collection_name=self.collection_name
        )
        print(f"Initialized Chroma collection '{collection_name}' at '{persist_dir}'.")

    def add_texts_with_embeddings(self, texts: list[str]):
        embeddings = embed_with_retries(self.embedding_model, texts)
        docs = [Document(page_content=text, metadata={"embedding": emb}) 
                for text, emb in zip(texts, embeddings)]
        self.vector_store.add_documents(docs)

    def search(self, query: str, k: int = 3):
        return self.vector_store.similarity_search(query, k=k)

    def persist(self):
        self.vector_store.persist()
        print(f"Persisted Chroma DB at '{self.persist_dir}'.")


# -------------------------------
# Main pipeline
# -------------------------------
def embed_and_store_in_chroma(
    file_path: str,
    columns: list[str],
    chunk_size: int = 1000,
    persist_dir: str = "./chroma_db",
    collection_name: str = "my_collection",
    max_workers: int = 4
):
    vector_store = ChromaVectorStoreIncremental(
        persist_dir=persist_dir,
        embedding_model=embedding_model,
        collection_name=collection_name
    )

    def process_chunk(chunk):
        texts = [row_to_text(row, columns) for _, row in chunk.iterrows()]
        try:
            vector_store.add_texts_with_embeddings(texts)
        except Exception as e:
            print(f"Chunk skipped due to error: {e}")

    # Parallel processing of chunks
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = [executor.submit(process_chunk, chunk) for chunk in chunked_dataframe(file_path, chunk_size)]
        for f in tqdm(futures, desc="Processing chunks"):
            f.result()

    vector_store.persist()
    print("✅ Completed embedding and storing all chunks in Chroma.")
