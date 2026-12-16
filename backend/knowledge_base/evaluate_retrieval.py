
import json
from pathlib import Path

import chromadb
from sentence_transformers import SentenceTransformer


BASE_DIR = Path(__file__).resolve().parents[2]

DATA_FILE = BASE_DIR / "data" / "reference_records.jsonl"
DB_PATH = BASE_DIR / "data" / "chroma_db"

print("Loading embedding model...")

model = SentenceTransformer(
    "sentence-transformers/all-MiniLM-L6-v2"
)

client = chromadb.PersistentClient(
    path=str(DB_PATH)
)

collection = client.get_collection(
    name="reference_knowledge"
)


def evaluate_retrieval():

    records = []

    with open(DATA_FILE, "r", encoding="utf-8") as file:

        for line in file:
            records.append(json.loads(line))

    # Select up to 20 questions from each dataset
    truthfulqa = [
        r for r in records if r["dataset"] == "TruthfulQA"
    ][:20]

    squad = [
        r for r in records if r["dataset"] == "SQuAD"
    ][:20]

    test_records = truthfulqa + squad

    if not test_records:
        print("No test records found.")
        return

    hits = 0

    print("\nStarting retrieval quality evaluation...\n")

    for record in test_records:

        question = record["question"]

        query_embedding = model.encode(
            question,
            normalize_embeddings=True
        ).tolist()

        results = collection.query(
            query_embeddings=[query_embedding],
            n_results=3,
            include=["metadatas", "distances"]
        )

        retrieved_metadata = results["metadatas"][0]

        # Check whether the original reference question
        # appears in the top 3 retrieved results
        relevant = any(
            item["question"] == question
            and item["dataset"] == record["dataset"]
            for item in retrieved_metadata
        )

        if relevant:
            hits += 1

        print(
            f"Question: {question[:75]}..."
        )
        print(
            "Relevant result found:",
            relevant
        )
        print("-" * 50)

    hit_rate = hits / len(test_records)

    print("\n========== EVALUATION SUMMARY ==========")
    print("Total test questions:", len(test_records))
    print("Relevant retrievals:", hits)
    print("Hit@3:", round(hit_rate * 100, 2), "%")


if __name__ == "__main__":
    evaluate_retrieval()
