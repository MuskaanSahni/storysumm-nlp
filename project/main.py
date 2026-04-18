"""Run the faithful dialogue summarization pipeline."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from context_builder import build_context
from qa_decomposition import generate_structured_info
from saliency import extract_salient_sentences
from summarizer import summarize_baseline, summarize_with_context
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
    parser.add_argument("--saliency-method", default="lexrank", choices=["lexrank", "tfidf"], help="Saliency method")
    parser.add_argument(
        "--skip-summarization",
        action="store_true",
        help="Run classical preprocessing only, without loading PEGASUS",
    )
    args = parser.parse_args()

    dialogue = _load_dialogue(args.input_file)
    salient_sentences = extract_salient_sentences(dialogue, method=args.saliency_method)
    structured_info = generate_structured_info(dialogue)
    context = build_context(salient_sentences, structured_info)

    print("\n--- INPUT DIALOGUE ---")
    print(dialogue)

    print("\n--- SALIENT SENTENCES ---")
    for sentence in salient_sentences:
        print(f"- {sentence}")

    print("\n--- STRUCTURED INFO ---")
    print(json.dumps(structured_info, indent=2, ensure_ascii=False))

    print("\n--- CONTEXT ---")
    print(context)

    if args.skip_summarization:
        print("\n--- BASELINE SUMMARY ---")
        print("Skipped by --skip-summarization")
        print("\n--- GUIDED SUMMARY ---")
        print("Skipped by --skip-summarization")
        return

    print("\n--- BASELINE SUMMARY ---")
    try:
        print(summarize_baseline(dialogue))
    except RuntimeError as exc:
        print(f"PEGASUS unavailable: {exc}")

    print("\n--- GUIDED SUMMARY ---")
    try:
        print(summarize_with_context(dialogue, context))
    except RuntimeError as exc:
        print(f"PEGASUS unavailable: {exc}")


def _load_dialogue(input_file: Path | None) -> str:
    if input_file is None:
        return SAMPLE_DIALOGUE
    if not input_file.exists():
        raise FileNotFoundError(f"Input file not found: {input_file}")
    return clean_text(input_file.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
