
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[2]

DB_PATH = BASE_DIR / "data" / "chroma_db"

# Load the same embedding model used during indexing
model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

# Connect to saved vector database
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name="reference_knowledge"
)


def search_knowledge(question, top_k=3):

    # Convert submitted question into an embedding
    question_embedding = model.encode(
        question,
        normalize_embeddings=True
    ).tolist()

    # Search for similar reference chunks
    results = collection.query(
        query_embeddings=[question_embedding],
        n_results=min(top_k, collection.count()),
        include=[
            "documents",
            "metadatas",
            "distances"
        ]
    )

    print("\nSEARCH QUESTION:", question)
    print("\nRETRIEVED REFERENCES:\n")

    for i, document in enumerate(results["documents"][0]):

        metadata = results["metadatas"][0][i]
        distance = results["distances"][0][i]

        print(f"Result {i + 1}")
        print("Dataset:", metadata["dataset"])
        print("Reference question:", metadata["question"])
        print("Reference answer:", metadata["reference_answer"])
        print("Distance:", round(distance, 4))
        print("Content:", document)
        print("-" * 60)


if __name__ == "__main__":

    user_question = input(
        "Enter a question to search the knowledge base: "
    )

    if user_question.strip():
        search_knowledge(user_question)
    else:
        print("Please enter a valid question.")
