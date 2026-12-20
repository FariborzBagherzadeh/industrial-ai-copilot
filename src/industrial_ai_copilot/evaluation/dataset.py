import json
from dataclasses import dataclass
from pathlib import Path


@dataclass
class EvaluationQuestion:
    question_id: str
    question: str
    language: str
    relevant_pages: set[tuple[str, int]]


STARTER_QUESTIONS = [
    (
        "en",
        "What is LinuxCNC?",
    ),
    (
        "en",
        "What are the hardware requirements for LinuxCNC?",
    ),
    (
        "en",
        "What does the latency test measure?",
    ),
    (
        "en",
        "How can I install LinuxCNC?",
    ),
    (
        "en",
        "Why is real-time performance important for LinuxCNC?",
    ),
    (
        "en",
        "Can I try LinuxCNC without installing it?",
    ),
    (
        "de",
        "Welche Hardwareanforderungen hat LinuxCNC?",
    ),
    (
        "de",
        "Wie kann ich LinuxCNC installieren?",
    ),
    (
        "de",
        "Was misst der Latenztest?",
    ),
    (
        "de",
        "Warum ist Echtzeitfähigkeit bei LinuxCNC wichtig?",
    ),
    (
        "en",
        "What is a real-time kernel?",
    ),
    (
        "de",
        "Kann ich LinuxCNC ohne Installation ausprobieren?",
    ),
]


def create_starter_dataset(path: Path) -> None:
    """Create an unlabeled evaluation dataset."""

    records = [
        {
            "question_id": f"q{index:03d}",
            "question": question,
            "language": language,
            "relevant_pages": [],
        }
        for index, (language, question) in enumerate(
            STARTER_QUESTIONS,
            start=1,
        )
    ]

    path.parent.mkdir(parents=True, exist_ok=True)

    with path.open("x", encoding="utf-8") as file:
        json.dump(
            records,
            file,
            ensure_ascii=False,
            indent=2,
        )


def load_dataset(path: Path) -> list[EvaluationQuestion]:
    with path.open(encoding="utf-8") as file:
        records = json.load(file)

    questions = []
    seen_ids = set()

    for record in records:
        question_id = record["question_id"]

        if question_id in seen_ids:
            raise ValueError(f"Duplicate question ID: {question_id}")

        if not record["question"].strip():
            raise ValueError(f"{question_id} has an empty question")

        relevant_pages = {
            (
                page["document_name"],
                page["page_number"],
            )
            for page in record["relevant_pages"]
        }

        if not relevant_pages:
            raise ValueError(
                f"{question_id} has no relevance judgments. "
                "Label the relevant pages before evaluation."
            )

        if any(page < 1 for _, page in relevant_pages):
            raise ValueError(f"{question_id} has an invalid page number")

        questions.append(
            EvaluationQuestion(
                question_id=question_id,
                question=record["question"],
                language=record["language"],
                relevant_pages=relevant_pages,
            )
        )

        seen_ids.add(question_id)

    if not questions:
        raise ValueError("Evaluation dataset is empty")

    return questions
