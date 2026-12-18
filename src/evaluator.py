
from pathlib import Path
from typing import Dict, List
import time

import pandas as pd

from src.llm import MissingAPIKeyError
from src.rag import HearthFibreRAG


def evaluate_questions(
    rag: HearthFibreRAG,
    questions_path: str | Path = "data/questions.csv",
    output_path: str | Path = "outputs/answers.csv",
    delay_seconds: int = 5,
) -> Path:
    """Process questions sequentially, saving progress and supporting resume."""

    q_path = Path(questions_path)
    if not q_path.is_file():
        raise FileNotFoundError(f"Questions file not found: {q_path}")

    df = pd.read_csv(q_path)

    if not {"id", "question"}.issubset(df.columns):
        raise ValueError("questions.csv must contain 'id' and 'question' columns.")

    out_path = Path(output_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Load previously completed answers.
    completed: Dict[str, Dict[str, str]] = {}

    if out_path.is_file():
        existing = pd.read_csv(out_path, dtype=str).fillna("")

        if {"id", "answer", "article_ids"}.issubset(existing.columns):
            for _, old_row in existing.iterrows():
                qid = old_row["id"].strip()
                answer = old_row["answer"].strip()

                if qid and answer and not answer.startswith("Error generating answer:"):
                    completed[qid] = {
                        "id": qid,
                        "answer": answer,
                        "article_ids": old_row["article_ids"].strip(),
                    }

    total = len(df)

    def save_progress() -> None:
        rows = []
        for _, question_row in df.iterrows():
            qid = str(question_row["id"]).strip()
            if qid in completed:
                rows.append(completed[qid])

        pd.DataFrame(
            rows,
            columns=["id", "answer", "article_ids"],
        ).to_csv(out_path, index=False, encoding="utf-8")

    for idx, row in df.iterrows():
        qid = str(row["id"]).strip()
        question = str(row["question"]).strip()

        if qid in completed:
            print(f"[{idx + 1}/{total}] Skipping {qid} (already completed).")
            continue

        print(f"\n[{idx + 1}/{total}] Processing {qid}...", flush=True)

        # Pause between Gemini requests.
        if completed:
            time.sleep(delay_seconds)

        try:
            result = rag.ask(question)

            completed[qid] = {
                "id": qid,
                "answer": result["answer"],
                "article_ids": ";".join(result["article_ids"]),
            }

            save_progress()
            print(f"Completed {qid}. Saved progress.", flush=True)

        except MissingAPIKeyError:
            save_progress()
            raise

        except Exception as exc:
            save_progress()
            raise RuntimeError(
                f"Stopped at question {qid}. "
                f"Completed answers have been saved. Error: {exc}"
            ) from exc

    save_progress()
    print(f"\nCompleted {len(completed)}/{total} questions.")

    return out_path
