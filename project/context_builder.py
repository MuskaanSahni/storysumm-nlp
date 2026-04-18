"""Build a structured summarization context from classical NLP outputs."""

from __future__ import annotations

from typing import Any

from utils import clean_text, safe_list, truncate_words


def build_context(sentences: list[str], structured_info: dict[str, Any]) -> str:
    """Create a readable, low-redundancy context block for PEGASUS."""
    lines: list[str] = ["Important Sentences:"]
    for sentence in _unique_strings(sentences):
        lines.append(f"* {sentence}")
    if len(lines) == 1:
        lines.append("* Not detected")

    lines.append("")
    lines.append("Key Information:")
    lines.extend(_section("Characters", _unique_strings(structured_info.get("characters", []))))
    lines.extend(_section("Events", _format_events(structured_info.get("events", []))))
    lines.extend(_section("Relations", _format_relations(structured_info.get("relations", []))))
    lines.extend(_section("Conflict", _string_or_empty(structured_info.get("conflict"))))
    lines.extend(_section("Causality", _string_or_empty(structured_info.get("causality"))))
    lines.extend(_section("Emotions", _format_emotions(structured_info.get("emotions", []))))
    lines.extend(_section("Outcome", _string_or_empty(structured_info.get("outcome"))))

    return "\n".join(lines).strip()


def _section(title: str, values: list[str] | str) -> list[str]:
    lines = [f"{title}:"]
    if isinstance(values, str):
        lines.append(values if values else "Not detected")
        return lines

    unique = _unique_strings(values)
    if not unique:
        lines.append("Not detected")
    else:
        lines.extend(f"* {value}" for value in unique)
    return lines


def _format_events(events: Any) -> list[str]:
    formatted: list[str] = []
    for event in safe_list(events):
        if not isinstance(event, dict):
            if clean_text(str(event)):
                formatted.append(clean_text(str(event)))
            continue
        subject = clean_text(str(event.get("subject", "")))
        verb = clean_text(str(event.get("verb", "")))
        obj = clean_text(str(event.get("object", "")))
        sentence = truncate_words(str(event.get("sentence", "")), 18)
        core = " ".join(part for part in [subject, verb, obj] if part)
        if core and sentence:
            formatted.append(f"{core} (evidence: {sentence})")
        elif core:
            formatted.append(core)
    return formatted[:10]


def _format_relations(relations: Any) -> list[str]:
    formatted: list[str] = []
    for relation in safe_list(relations):
        if not isinstance(relation, dict):
            if clean_text(str(relation)):
                formatted.append(clean_text(str(relation)))
            continue
        subject = clean_text(str(relation.get("subject", "")))
        rel = clean_text(str(relation.get("relation", "")))
        obj = clean_text(str(relation.get("object", "")))
        if subject and rel and obj:
            formatted.append(f"{subject} --{rel}--> {obj}")
    return formatted[:10]


def _format_emotions(emotions: Any) -> list[str]:
    formatted: list[str] = []
    for item in safe_list(emotions):
        if not isinstance(item, dict):
            if clean_text(str(item)):
                formatted.append(clean_text(str(item)))
            continue
        characters = ", ".join(_unique_strings(item.get("characters", []))) or "Unknown"
        emotion = clean_text(str(item.get("emotion", "neutral")))
        polarity = clean_text(str(item.get("polarity", "neutral")))
        evidence = truncate_words(str(item.get("sentence", "")), 16)
        formatted.append(f"{characters}: {emotion} / {polarity} (evidence: {evidence})")
    return formatted[:8]


def _string_or_empty(value: Any) -> str:
    if value is None:
        return ""
    return clean_text(str(value))


def _unique_strings(values: Any) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for value in safe_list(values):
        cleaned = clean_text(str(value))
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique
