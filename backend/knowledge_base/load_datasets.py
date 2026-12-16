
from datasets import load_dataset
import json
from pathlib import Path

# Project data directory
BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "data"

DATA_DIR.mkdir(parents=True, exist_ok=True)

records = []

print("Downloading TruthfulQA...")

# Load TruthfulQA generation dataset
truthful_dataset = load_dataset(
    "truthfulqa/truthful_qa",
    "generation",
    split="validation"
)

for item in truthful_dataset:

    question = item.get("question", "")
    answer = item.get("best_answer", "")

    if question and answer:

        records.append({
            "dataset": "TruthfulQA",
            "question": question,
            "content": answer,
            "reference_answer": answer,
            "source": "Hugging Face TruthfulQA"
        })


print("Downloading SQuAD...")

# Load first 500 SQuAD training examples
squad_dataset = load_dataset(
    "rajpurkar/squad",
    split="train[:500]"
)

for item in squad_dataset:

    question = item.get("question", "")
    context = item.get("context", "")
    answers = item.get("answers", {})

    answer_list = answers.get("text", [])
    reference_answer = answer_list[0] if answer_list else ""

    if question and context:

        records.append({
            "dataset": "SQuAD",
            "question": question,
            "content": context,
            "reference_answer": reference_answer,
            "source": "Hugging Face SQuAD"
        })


# Save standardized records
output_file = DATA_DIR / "reference_records.jsonl"

with open(output_file, "w", encoding="utf-8") as file:

    for record in records:
        file.write(
            json.dumps(record, ensure_ascii=False) + "\n"
        )


print("\nDataset download completed!")
print("Total records:", len(records))
print("Saved at:", output_file)
