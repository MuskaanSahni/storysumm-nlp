"""Sentence saliency extraction using LexRank and TF-IDF."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import clean_text, compute_similarity_matrix, remove_stopwords, sentence_tokenize


def extract_salient_sentences(text: str, method: str = "lexrank") -> list[str]:
    """Extract the most salient dialogue sentences.

    Args:
        text: Raw dialogue text.
        method: "lexrank" for graph centrality or "tfidf" for a frequency
            baseline.

    Returns:
        A list of salient sentences in original dialogue order.
    """
    sentences = sentence_tokenize(text)
    if not sentences:
        return []

    top_k = _select_count(len(sentences))
    method = method.lower().strip()

    if method == "lexrank":
        ranked_indices = _rank_lexrank(sentences)
    elif method in {"tfidf", "tf-idf"}:
        ranked_indices = _rank_tfidf(sentences)
    else:
        raise ValueError("method must be either 'lexrank' or 'tfidf'")

    selected = sorted(ranked_indices[:top_k])
    return [clean_text(sentences[index]) for index in selected if clean_text(sentences[index])]


def _select_count(sentence_count: int) -> int:
    if sentence_count <= 5:
        return sentence_count
    return min(5, max(3, math.ceil(sentence_count * 0.35)))


def _rank_lexrank(sentences: list[str]) -> list[int]:
    similarity = compute_similarity_matrix(sentences)
    if similarity.size == 0:
        return []

    graph = nx.Graph()
    graph.add_nodes_from(range(len(sentences)))

    threshold = _adaptive_threshold(similarity)
    for i in range(len(sentences)):
        for j in range(i + 1, len(sentences)):
            weight = float(similarity[i, j])
            if weight > threshold:
                graph.add_edge(i, j, weight=weight)

    if graph.number_of_edges() == 0:
        return _rank_tfidf(sentences)

    try:
        scores = nx.pagerank(graph, weight="weight", max_iter=200, tol=1.0e-6)
    except nx.PowerIterationFailedConvergence:
        return _rank_tfidf(sentences)

    return sorted(scores, key=lambda index: scores[index], reverse=True)


def _adaptive_threshold(similarity: np.ndarray) -> float:
    non_zero = similarity[similarity > 0]
    if non_zero.size == 0:
        return 0.0
    return float(np.percentile(non_zero, 40))


def _rank_tfidf(sentences: list[str]) -> list[int]:
    normalized = [remove_stopwords(sentence) or clean_text(sentence) for sentence in sentences]
    try:
        vectorizer = TfidfVectorizer(ngram_range=(1, 2), lowercase=True)
        tfidf = vectorizer.fit_transform(normalized)
        lengths = np.maximum(1, np.array([len(sentence.split()) for sentence in normalized]))
        scores = np.asarray(tfidf.sum(axis=1)).ravel() / np.sqrt(lengths)
    except ValueError:
        scores = np.array([len(remove_stopwords(sentence).split()) for sentence in sentences], dtype=float)

    indexed_scores = list(enumerate(scores))
    indexed_scores.sort(key=lambda item: (item[1], -item[0]), reverse=True)
    return [index for index, _ in indexed_scores]
