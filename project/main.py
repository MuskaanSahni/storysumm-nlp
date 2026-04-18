"""Run the faithful dialogue summarization pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from context_builder import build_context
from qa_decomposition import generate_structured_info
from saliency import extract_salient_sentences
from summarizer import summarize_pair
from utils import clean_text


SAMPLE_DIALOGUE = """Amanda: I baked cookies for the office party tomorrow.
Jerry: That's great, but Sam said the party was cancelled because the client meeting moved.
Amanda: Really? I spent all evening making them.
Jerry: I know, I'm sorry. Sam forgot to tell everyone.
Amanda: That's a problem. I could have used the time to finish the report.
Jerry: Maybe bring them anyway. The team will be happy, and we can discuss the report after lunch.
Amanda: Fine, I'll bring the cookies and ask Sam to update the calendar.
Jerry: Thanks. In the end, we should still be ready for the client."""


def main() -> None:
    parser = argparse.ArgumentParser(description="Classical NLP + PEGASUS dialogue summarization")
    parser.add_argument("--input-file", type=Path, help="Optional text file containing a SAMSum-style dialogue")
    parser.add_argument(
        "--sample-dialogue",
        action="store_true",
        help="Use the built-in toy dialogue instead of loading SAMSum",
    )
    parser.add_argument(
        "--dataset-name",
        default="knkarthick/samsum",
        help="HuggingFace dataset name for SAMSum-compatible data",
    )
    parser.add_argument("--split", default="test", help="Dataset split to run: train, validation/val, or test")
    parser.add_argument("--sample-index", type=int, default=0, help="Start index in the selected SAMSum split")
    parser.add_argument("--limit", type=int, default=1, help="Number of dataset examples to process")
    parser.add_argument("--output-file", type=Path, help="Optional JSONL file for batch results")
    parser.add_argument("--saliency-method", default="lexrank", choices=["lexrank", "tfidf"], help="Saliency method")
    parser.add_argument(
        "--skip-summarization",
        action="store_true",
        help="Run classical preprocessing only, without loading PEGASUS",
    )
    args = parser.parse_args()

    examples = _load_examples(args)
    results: list[dict[str, Any]] = []

    for position, example in enumerate(examples, start=1):
        result = _run_pipeline(example, args.saliency_method, args.skip_summarization)
        results.append(result)
        _print_result(result, position=position, total=len(examples), show_details=len(examples) == 1)

    if args.output_file:
        _write_jsonl(args.output_file, results)
        print(f"\nSaved results to {args.output_file}")


def _run_pipeline(example: dict[str, Any], saliency_method: str, skip_summarization: bool) -> dict[str, Any]:
    dialogue = clean_text(str(example["dialogue"]))
    salient_sentences = extract_salient_sentences(dialogue, method=saliency_method)
    structured_info = generate_structured_info(dialogue)
    context = build_context(salient_sentences, structured_info)

    result: dict[str, Any] = {
        "id": example.get("id"),
        "dialogue": dialogue,
        "reference_summary": example.get("summary", ""),
        "salient_sentences": salient_sentences,
        "structured_info": structured_info,
        "context": context,
        "baseline_summary": "",
        "guided_summary": "",
        "summarization_error": "",
    }

    if skip_summarization:
        result["baseline_summary"] = "Skipped by --skip-summarization"
        result["guided_summary"] = "Skipped by --skip-summarization"
        return result

    try:
        summaries = summarize_pair(dialogue, context)
        result["baseline_summary"] = summaries["baseline"]
        result["guided_summary"] = summaries["guided"]
    except RuntimeError as exc:
        result["summarization_error"] = str(exc)
        result["baseline_summary"] = f"PEGASUS unavailable: {exc}"
        result["guided_summary"] = f"PEGASUS unavailable: {exc}"

    return result


def _print_result(result: dict[str, Any], position: int, total: int, show_details: bool) -> None:
    if total > 1:
        print(f"\n================ EXAMPLE {position}/{total} | ID: {result.get('id')} ================")

    print("\n--- INPUT DIALOGUE ---")
    print(result["dialogue"])

    if result.get("reference_summary"):
        print("\n--- REFERENCE SUMMARY ---")
        print(result["reference_summary"])

    print("\n--- SALIENT SENTENCES ---")
    for sentence in result["salient_sentences"]:
        print(f"- {sentence}")

    if show_details:
        print("\n--- STRUCTURED INFO ---")
        print(json.dumps(result["structured_info"], indent=2, ensure_ascii=False))

        print("\n--- CONTEXT ---")
        print(result["context"])

    print("\n--- BASELINE SUMMARY ---")
    print(result["baseline_summary"])

    print("\n--- GUIDED SUMMARY ---")
    print(result["guided_summary"])


def _load_examples(args: argparse.Namespace) -> list[dict[str, Any]]:
    if args.input_file is not None:
        return [{"id": "input-file", "dialogue": _load_dialogue(args.input_file), "summary": ""}]

    if args.sample_dialogue:
        return [{"id": "sample-dialogue", "dialogue": SAMPLE_DIALOGUE, "summary": ""}]

    return _load_samsum_examples(
        dataset_name=args.dataset_name,
        split=args.split,
        start=args.sample_index,
        limit=args.limit,
    )


def _load_samsum_examples(dataset_name: str, split: str, start: int, limit: int) -> list[dict[str, Any]]:
    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The SAMSum dataset loader requires the 'datasets' package. "
            "Install it with: python -m pip install datasets"
        ) from exc

    if start < 0:
        raise ValueError("--sample-index must be >= 0")
    if limit <= 0:
        raise ValueError("--limit must be >= 1")

    dataset = _load_split_with_aliases(load_dataset, dataset_name, split)
    end = min(start + limit, len(dataset))
    if start >= len(dataset):
        raise IndexError(f"--sample-index {start} is outside split '{split}' with {len(dataset)} rows")

    examples: list[dict[str, Any]] = []
    for row in dataset.select(range(start, end)):
        examples.append(
            {
                "id": row.get("id", f"{split}-{len(examples)}"),
                "dialogue": row["dialogue"],
                "summary": row.get("summary", ""),
            }
        )
    return examples


def _load_split_with_aliases(load_dataset_fn, dataset_name: str, split: str):
    split_aliases = [split]
    if split == "validation":
        split_aliases.append("val")
    elif split == "val":
        split_aliases.append("validation")

    errors: list[Exception] = []
    for split_name in split_aliases:
        try:
            return load_dataset_fn(dataset_name, split=split_name)
        except Exception as exc:
            errors.append(exc)
    raise RuntimeError(
        f"Could not load split '{split}' from dataset '{dataset_name}'. "
        f"Last error: {errors[-1]}"
    )


def _load_dialogue(input_file: Path | None) -> str:
    if input_file is None:
        return SAMPLE_DIALOGUE
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    return clean_text(input_file.read_text(encoding="utf-8"))


def _write_jsonl(path: Path, results: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as file:
        for result in results:
            file.write(json.dumps(result, ensure_ascii=False) + "\n")


if __name__ == "__main__":
    try:
        main()
    except RuntimeError as exc:
        raise SystemExit(f"Error: {exc}") from exc
