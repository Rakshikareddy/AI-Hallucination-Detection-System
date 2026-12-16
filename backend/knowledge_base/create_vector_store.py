
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


# Project paths
BASE_DIR = Path(__file__).resolve().parents[2]

CHUNKS_FILE = BASE_DIR / "data" / "reference_chunks.jsonl"
DB_PATH = BASE_DIR / "data" / "chroma_db"

# Load embedding model
print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Create persistent ChromaDB client
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

# Create or access collection
collection = client.get_or_create_collection(
    name="reference_knowledge",
    metadata={"hnsw:space": "cosine"}
)


def build_vector_store():

    chunks = []

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:

        for line in file:
            chunks.append(json.loads(line))

    if not chunks:
        print("No chunks found!")
        return

    print("Total chunks:", len(chunks))

    # Process in batches to manage memory
    batch_size = 64

    for start in range(0, len(chunks), batch_size):

        batch = chunks[start:start + batch_size]

        documents = [
            item["text"] for item in batch
        ]

        ids = [
            item["id"] for item in batch
        ]

        metadatas = [
            {
                "dataset": item["dataset"],
                "question": item["question"],
                "reference_answer": item["reference_answer"],
                "source": item["source"],
                "chunk_index": item["chunk_index"]
            }
            for item in batch
        ]

        # Convert text into numerical embeddings
        embeddings = model.encode(
            documents,
            normalize_embeddings=True,
            show_progress_bar=False
        ).tolist()

        # Store everything in ChromaDB
        collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas,
            embeddings=embeddings
        )

        print(
            f"Indexed {min(start + batch_size, len(chunks))}"
            f"/{len(chunks)} chunks"
        )

    print("\nVector database creation completed!")
    print("Total indexed records:", collection.count())
    print("Database location:", DB_PATH)


if __name__ == "__main__":
    build_vector_store()
