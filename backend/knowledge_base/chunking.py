
import json
from pathlib import Path


BASE_DIR = Path(__file__).resolve().parents[2]

INPUT_FILE = BASE_DIR / "data" / "reference_records.jsonl"
OUTPUT_FILE = BASE_DIR / "data" / "reference_chunks.jsonl"

# Chunking configuration
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 150


def split_into_chunks(text):

    text = text.strip()

    if not text:
        return []

    chunks = []
    start = 0

    while start < len(text):

        end = min(start + CHUNK_SIZE, len(text))

        # Avoid cutting words in half
        if end < len(text):
            boundary = text.rfind(" ", start, end)

            if boundary > start:
                end = boundary

        chunk = text[start:end].strip()

        if chunk:
            chunks.append(chunk)

        if end >= len(text):
            break

        start = max(end - CHUNK_OVERLAP, start + 1)

    return chunks


def create_chunks():

    all_chunks = []

    with open(INPUT_FILE, "r", encoding="utf-8") as file:

        for record_number, line in enumerate(file):

            record = json.loads(line)

            question = record["question"]
            content = record["content"]

            # Include the question to improve retrieval
            text = (
                f"Question: {question}\n"
                f"Reference information: {content}"
            )

            chunks = split_into_chunks(text)

            for chunk_number, chunk in enumerate(chunks):

                all_chunks.append({
                    "id": f"{record_number}_{chunk_number}",
                    "text": chunk,
                    "dataset": record["dataset"],
                    "question": question,
                    "reference_answer": record.get(
                        "reference_answer", ""
                    ),
                    "source": record.get("source", ""),
                    "chunk_index": chunk_number
                })

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:

        for chunk in all_chunks:
            file.write(
                json.dumps(chunk, ensure_ascii=False) + "\n"
            )

    print("Chunking completed!")
    print("Total chunks:", len(all_chunks))
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    create_chunks()
