"""Shared utilities for classical dialogue preprocessing."""

from __future__ import annotations

import re
import string
from typing import Iterable

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


FALLBACK_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "been",
    "but",
    "by",
    "for",
    "from",
    "had",
    "has",
    "have",
    "he",
    "her",
    "hers",
    "him",
    "his",
    "i",
    "if",
    "in",
    "is",
    "it",
    "its",
    "me",
    "my",
    "of",
    "on",
    "or",
    "our",
    "ours",
    "she",
    "so",
    "that",
    "the",
    "their",
    "them",
    "then",
    "there",
    "they",
    "this",
    "to",
    "was",
    "we",
    "were",
    "what",
    "when",
    "where",
    "who",
    "will",
    "with",
    "you",
    "your",
}


def clean_text(text: str) -> str:
    """Normalize whitespace and common typographic punctuation."""
    if not text:
        return ""

    replacements = {
        "\u2018": "'",
        "\u2019": "'",
        "\u201c": '"',
        "\u201d": '"',
        "\u2013": "-",
        "\u2014": "-",
        "\xa0": " ",
    }
    for source, target in replacements.items():
        text = text.replace(source, target)

    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n\s+", "\n", text)
    text = re.sub(r"\s+\n", "\n", text)
    return text.strip()


def get_stopwords() -> set[str]:
    """Return English stopwords from NLTK, with a built-in fallback."""
    try:
        from nltk.corpus import stopwords

        return set(stopwords.words("english"))
    except Exception:
        return set(FALLBACK_STOPWORDS)


def remove_stopwords(text: str) -> str:
    """Remove stopwords and punctuation while preserving readable tokens."""
    stop_words = get_stopwords()
    tokens = re.findall(r"[A-Za-z][A-Za-z']*", text.lower())
    filtered = [
        token.strip(string.punctuation)
        for token in tokens
        if token and token not in stop_words and token.strip(string.punctuation)
    ]
    return " ".join(filtered)


def sentence_tokenize(text: str) -> list[str]:
    """Tokenize dialogue into utterance-like sentences.

    SAMSum examples are line-oriented, so this function first preserves
    non-empty dialogue turns. For prose paragraphs it falls back to NLTK and,
    finally, a regex splitter when NLTK data is not installed.
    """
    text = clean_text(text)
    if not text:
        return []

    lines = [clean_text(line) for line in text.splitlines() if clean_text(line)]
    if len(lines) > 1:
        utterances: list[str] = []
        for line in lines:
            if len(line.split()) <= 35:
                utterances.append(line)
                continue
            utterances.extend(_split_prose_sentences(line))
        return _deduplicate_preserve_order(utterances)

    return _deduplicate_preserve_order(_split_prose_sentences(text))


def _split_prose_sentences(text: str) -> list[str]:
    try:
        from nltk.tokenize import sent_tokenize

        sentences = sent_tokenize(text)
    except Exception:
        sentences = re.split(r"(?<=[.!?])\s+|\n+", text)

    return [clean_text(sentence) for sentence in sentences if clean_text(sentence)]


def compute_similarity_matrix(sentences: list[str]) -> np.ndarray:
    """Compute a TF-IDF cosine similarity matrix for sentences."""
    if not sentences:
        return np.zeros((0, 0), dtype=float)
    if len(sentences) == 1:
        return np.ones((1, 1), dtype=float)

    normalized = [remove_stopwords(sentence) or clean_text(sentence) for sentence in sentences]
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        tfidf = vectorizer.fit_transform(normalized)
        matrix = cosine_similarity(tfidf)
    except ValueError:
        matrix = np.eye(len(sentences), dtype=float)

    np.fill_diagonal(matrix, 0.0)
    return matrix


def safe_list(value: object) -> list:
    """Return value as a list without treating strings as iterables."""
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, tuple):
        return list(value)
    return [value]


def truncate_words(text: str, max_words: int) -> str:
    """Truncate text by words without breaking on very small limits."""
    words = clean_text(text).split()
    if max_words <= 0 or len(words) <= max_words:
        return " ".join(words)
    return " ".join(words[:max_words]).rstrip(" ,.;:") + "..."


def _deduplicate_preserve_order(items: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    unique: list[str] = []
    for item in items:
        cleaned = clean_text(item)
        key = cleaned.lower()
        if cleaned and key not in seen:
            seen.add(key)
            unique.append(cleaned)
    return unique
