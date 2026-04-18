"""Sentence saliency extraction using LexRank and TF-IDF."""

from __future__ import annotations

import math

import networkx as nx
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer

from utils import clean_text, compute_similarity_matrix, remove_stopwords, sentence_tokenize


LOW_SIGNAL_UTTERANCES = {
    "bye",
    "bye bye",
    "hi",
    "hello",
    "hey",
    "ok",
    "okay",
    "alright",
    "thanks",
    "thank you",
    "if you say so",
    "urgh",
}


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

    candidate_indices = [index for index, sentence in enumerate(sentences) if _is_informative_sentence(sentence)]
    if len(candidate_indices) >= 3:
        candidate_sentences = [sentences[index] for index in candidate_indices]
    else:
        candidate_indices = list(range(len(sentences)))
        candidate_sentences = sentences

    top_k = _select_count(len(candidate_sentences))
    method = method.lower().strip()

    if method == "lexrank":
        ranked_candidate_indices = _rank_lexrank(candidate_sentences)
    elif method in {"tfidf", "tf-idf"}:
        ranked_candidate_indices = _rank_tfidf(candidate_sentences)
    else:
        raise ValueError("method must be either 'lexrank' or 'tfidf'")

    ranked_candidate_indices = _rerank_with_dialogue_cues(candidate_sentences, ranked_candidate_indices)
    ranked_indices = [candidate_indices[index] for index in ranked_candidate_indices]
    selected = sorted(ranked_indices[:top_k])
    return [clean_text(sentences[index]) for index in selected if clean_text(sentences[index])]


def _select_count(sentence_count: int) -> int:
    if sentence_count <= 5:
        return sentence_count
    if sentence_count >= 8:
        return 5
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


def _is_informative_sentence(sentence: str) -> bool:
    content = _strip_speaker(sentence).lower()
    content = clean_text(content.replace("🙂", ""))
    if not content:
        return False
    if "<file_" in content or content.startswith("<") and content.endswith(">"):
        return False
    words = [word for word in content.replace("'", " ").split() if word.isalpha()]
    if not words:
        return False
    if content.rstrip(".!?").strip() in LOW_SIGNAL_UTTERANCES:
        return False
    if len(words) <= 2 and all(word in LOW_SIGNAL_UTTERANCES for word in words):
        return False
    return True


def _strip_speaker(sentence: str) -> str:
    if ":" not in sentence:
        return sentence
    return sentence.split(":", 1)[1].strip()


def _rerank_with_dialogue_cues(sentences: list[str], ranked_indices: list[int]) -> list[int]:
    rank_bonus = {index: len(ranked_indices) - rank for rank, index in enumerate(ranked_indices)}
    scored = []
    for index, sentence in enumerate(sentences):
        score = (rank_bonus.get(index, 0) * 0.3) + _dialogue_salience_bonus(sentence)
        scored.append((index, score))
    scored.sort(key=lambda item: (item[1], -item[0]), reverse=True)
    return [index for index, _ in scored]


def _dialogue_salience_bonus(sentence: str) -> float:
    content = _strip_speaker(sentence).lower()
    words = set(content.replace("'", " ").split())
    bonus = 0.0

    if "?" in content:
        bonus += 3.0
    if "number" in words or "phone" in words:
        bonus += 2.5
    if "can't find" in content or "cant find" in content or "cannot find" in content:
        bonus += 4.0
    if "don't have" in content or "do not have" in content:
        bonus += 3.0
    if any(cue in words for cue in {"ask", "call", "called", "text", "texted", "contact"}):
        bonus += 3.0
    if any(cue in words for cue in {"need", "needs", "should", "rather"}):
        bonus += 1.5
    if "sorry" in words:
        bonus += 1.5
    if content.rstrip(".!?").strip() in {"lemme check", "let me check", "if you say so"}:
        bonus -= 4.0
    return bonus
