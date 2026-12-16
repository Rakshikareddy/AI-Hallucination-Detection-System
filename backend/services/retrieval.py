
from pathlib import Path
from functools import lru_cache

import chromadb
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "data" / "chroma_db"

MODEL_NAME = "sentence-transformers/all-MiniLM-L6-v2"


@lru_cache(maxsize=1)
def get_embedding_model():

    return SentenceTransformer(MODEL_NAME)


@lru_cache(maxsize=1)
def get_collection():

    client = chromadb.PersistentClient(
        path=str(DB_PATH)
    )

    return client.get_collection(
        name="reference_knowledge"
    )


def retrieve_references(question: str, top_k: int = 3):

    collection = get_collection()

    if collection.count() == 0:
        return []

    model = get_embedding_model()

    # Convert submitted question into an embedding
    query_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    # Search ChromaDB
    results = collection.query(
        query_embeddings=[query_embedding],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    references = []

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        references.append({
            "content": document,
            "dataset": metadata.get("dataset"),
            "reference_question": metadata.get("question"),
            "reference_answer": metadata.get("reference_answer"),
            "source": metadata.get("source"),
            "distance": round(float(distance), 4),
            "similarity_score": round(
                max(0.0, min(1.0, 1.0 - float(distance))),
                4
            )
        })

    return references
