"""Classical narrative decomposition for dialogue summarization.

The module intentionally avoids LLM calls. It uses spaCy NER and dependency
parsing for entity, SRL-style event, and OpenIE-style relation extraction, plus
rule-based discourse markers and a compact emotion lexicon.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

try:
    import spacy
except ImportError:  # pragma: no cover - exercised only in minimal environments
    spacy = None

from utils import clean_text, sentence_tokenize, truncate_words


CONFLICT_KEYWORDS = {
    "argue",
    "argued",
    "arguing",
    "argument",
    "blame",
    "conflict",
    "fight",
    "fighting",
    "issue",
    "mad",
    "problem",
    "upset",
    "wrong",
}

CAUSALITY_MARKERS = {
    "because",
    "since",
    "so",
    "therefore",
    "thus",
    "due to",
    "as a result",
    "that's why",
}

OUTCOME_MARKERS = {
    "finally",
    "in the end",
    "eventually",
    "at last",
    "ended up",
    "decided",
    "agreed",
    "resolved",
}

EMOTION_LEXICON: dict[str, set[str]] = {
    "joy": {"happy", "glad", "great", "awesome", "love", "excited", "delighted", "pleased"},
    "sadness": {"sad", "sorry", "miss", "lonely", "hurt", "cry", "upset", "disappointed"},
    "anger": {"angry", "mad", "annoyed", "furious", "hate", "argue", "fight", "blame"},
    "fear": {"afraid", "scared", "worried", "nervous", "anxious", "panic", "terrified"},
    "surprise": {"surprised", "wow", "unexpected", "suddenly", "really", "unbelievable"},
    "disgust": {"disgusting", "gross", "awful", "terrible", "sick", "hate"},
    "trust": {"trust", "sure", "promise", "believe", "thanks", "thank", "appreciate"},
    "anticipation": {"plan", "hope", "soon", "tomorrow", "later", "expect", "waiting"},
}

FIRST_PERSON = {"i", "me", "my", "mine", "we", "us", "our", "ours"}
DUMMY_SUBJECTS = {"that", "this", "it", "there"}
LOW_VALUE_VERBS = {"be", "know"}
NON_CHARACTER_TOKENS = {
    "Alright",
    "Ask",
    "Bye",
    "Fine",
    "He",
    "Hey",
    "If",
    "Just",
    "Lemme",
    "Okay",
    "She",
    "Sorry",
    "Thanks",
    "They",
    "Urgh",
    "We",
    "You",
    "Don",
}
LOW_SIGNAL_CONTENT = {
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
    "lemme check",
    "let me check",
    "urgh",
}


def generate_structured_info(text: str) -> dict[str, Any]:
    """Generate structured dialogue information using classical NLP."""
    text = clean_text(text)
    nlp = _load_spacy()
    doc = nlp(text)
    sentences = sentence_tokenize(text)

    speakers = _extract_speakers(text)
    characters = _extract_characters(doc, speakers)
    events = _extract_events(sentences, nlp)
    relations = _extract_relations(sentences, nlp)
    emotions = _detect_emotions(sentences, nlp)

    return {
        "characters": characters,
        "events": events,
        "relations": relations,
        "conflict": _extract_rule_based(sentences, CONFLICT_KEYWORDS),
        "causality": _extract_rule_based(sentences, CAUSALITY_MARKERS),
        "emotions": emotions,
        "outcome": _extract_rule_based(sentences, OUTCOME_MARKERS),
    }


class _SimpleDoc:
    """Tiny fallback object used when spaCy is not installed."""

    def __init__(self, text: str) -> None:
        self.text = text
        self.ents: list[Any] = []

    def __bool__(self) -> bool:
        return bool(self.text)

    def __iter__(self):
        return iter(())

    def has_annotation(self, _: str) -> bool:
        return False


class _SimpleNLP:
    pipe_names: list[str] = []

    def __call__(self, text: str) -> _SimpleDoc:
        return _SimpleDoc(text)


@lru_cache(maxsize=1)
def _load_spacy() -> Any:
    if spacy is None:
        return _SimpleNLP()
    try:
        return spacy.load("en_core_web_sm")
    except OSError:
        nlp = spacy.blank("en")
        if "sentencizer" not in nlp.pipe_names:
            nlp.add_pipe("sentencizer")
        return nlp


def _extract_speakers(text: str) -> list[str]:
    speakers: list[str] = []
    for line in text.splitlines():
        match = re.match(r"^\s*([A-Z][A-Za-z0-9_ .'-]{0,40})\s*:", line)
        if not match:
            continue
        speaker = clean_text(match.group(1))
        if speaker and speaker.lower() not in {item.lower() for item in speakers}:
            speakers.append(speaker)
    return speakers


def _extract_characters(doc: Any, speakers: list[str]) -> list[str]:
    characters = list(speakers)
    person_entities: list[str] = []
    for entity in doc.ents:
        if entity.label_ == "PERSON":
            name = clean_text(entity.text)
            if name:
                person_entities.append(name)

    fallback_names = _extract_capitalized_names(getattr(doc, "text", ""))
    for name in person_entities + fallback_names:
        if (
            name
            and name not in NON_CHARACTER_TOKENS
            and name.lower() not in {item.lower() for item in characters}
        ):
            characters.append(name)
    return characters


def _extract_capitalized_names(text: str) -> list[str]:
    excluded = {
        "I",
        "The",
        "That",
        "This",
        "Really",
        "Fine",
        "Maybe",
        "Thanks",
        "In",
        "Monday",
        "Tuesday",
        "Wednesday",
        "Thursday",
        "Friday",
        "Saturday",
        "Sunday",
        *NON_CHARACTER_TOKENS,
    }
    names: list[str] = []
    for match in re.finditer(r"\b[A-Z][a-z]{1,}\b", text):
        name = match.group(0)
        if name not in excluded and name.lower() not in {item.lower() for item in names}:
            names.append(name)
    return names


def _extract_events(sentences: list[str], nlp: Any) -> list[dict[str, str]]:
    events: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    for sentence in sentences:
        speaker, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue
        doc = nlp(content)
        extracted = _extract_svo_from_doc(doc, speaker=speaker)
        if not extracted and speaker:
            extracted = _fallback_speaker_event(content, speaker)

        for event in extracted:
            if not _is_informative_event(event):
                continue
            key = (
                event.get("subject", "").lower(),
                event.get("verb", "").lower(),
                event.get("object", "").lower(),
            )
            if key in seen:
                continue
            seen.add(key)
            event["sentence"] = sentence
            events.append(event)

    return events[:12]


def _extract_relations(sentences: list[str], nlp: Any) -> list[dict[str, str]]:
    relations: list[dict[str, str]] = []
    seen: set[tuple[str, str, str]] = set()

    for sentence in sentences:
        speaker, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue
        doc = nlp(content)

        if not _has_parser(doc):
            for event in _fallback_speaker_event(content, speaker or "unspecified"):
                relation = {
                    "subject": event["subject"],
                    "relation": event["verb"],
                    "object": event.get("object", ""),
                    "evidence": sentence,
                }
                key = (relation["subject"].lower(), relation["relation"].lower(), relation["object"].lower())
                if relation["subject"] and relation["relation"] and key not in seen:
                    seen.add(key)
                    relations.append(relation)
            continue

        for event in _extract_svo_from_doc(doc, speaker=speaker):
            if not _is_informative_event(event):
                continue
            relation = {
                "subject": event["subject"],
                "relation": event["verb"],
                "object": event.get("object", ""),
                "evidence": sentence,
            }
            key = (relation["subject"].lower(), relation["relation"].lower(), relation["object"].lower())
            if relation["subject"] and relation["relation"] and key not in seen:
                seen.add(key)
                relations.append(relation)

        for prep_relation in _extract_prepositional_relations(doc, sentence):
            key = (
                prep_relation["subject"].lower(),
                prep_relation["relation"].lower(),
                prep_relation["object"].lower(),
            )
            if key not in seen:
                seen.add(key)
                relations.append(prep_relation)

    return relations[:12]


def _extract_svo_from_doc(doc: Any, speaker: str | None = None) -> list[dict[str, str]]:
    if not _has_parser(doc):
        return []

    events: list[dict[str, str]] = []
    for token in doc:
        if token.pos_ not in {"VERB", "AUX"}:
            continue
        if token.dep_ in {"aux", "auxpass"}:
            continue

        subject = _find_subject(token)
        obj = _find_object(token)

        if not subject and token.dep_ == "ROOT":
            subject = _find_subject_in_ancestors(token)
        if not subject:
            subject = _find_subject_in_ancestors(token)
        subject_text = _resolve_subject(_span_text(subject), speaker)
        object_text = _span_text(obj)

        if subject_text or object_text:
            events.append(
                {
                    "subject": subject_text or "unspecified",
                    "verb": _verb_phrase(token),
                    "object": object_text,
                }
            )

    return events


def _is_informative_event(event: dict[str, str]) -> bool:
    subject = clean_text(event.get("subject", "")).lower()
    verb = clean_text(event.get("verb", "")).lower()
    obj = clean_text(event.get("object", ""))
    obj_lower = obj.lower()

    if not verb:
        return False
    if "<file_" in obj_lower:
        return False
    if verb == "said" and (not obj or _is_low_signal_content(obj)):
        return False
    if verb.endswith(" be") and not obj:
        return False
    if subject in DUMMY_SUBJECTS and verb in LOW_VALUE_VERBS:
        return False
    if subject == "unspecified" and (not obj or obj.lower() in {"them", "it", "this", "that"}):
        return False
    if verb in LOW_VALUE_VERBS and not obj:
        return False
    return True


def _fallback_speaker_event(content: str, speaker: str) -> list[dict[str, str]]:
    words = re.findall(r"[A-Za-z']+", content)
    if not words:
        return []
    lowered = [word.lower() for word in words]
    for cue in ("will", "can", "need", "want", "going", "decided", "agreed", "asked", "said"):
        if cue in lowered:
            index = lowered.index(cue)
            return [
                {
                    "subject": speaker,
                    "verb": words[index],
                    "object": truncate_words(" ".join(words[index + 1 :]), 12),
                }
            ]
    return [{"subject": speaker, "verb": "said", "object": truncate_words(content, 14)}]


def _extract_prepositional_relations(doc: Any, evidence: str) -> list[dict[str, str]]:
    if not _has_parser(doc):
        return []

    relations: list[dict[str, str]] = []
    for token in doc:
        if token.dep_ != "prep":
            continue
        pobj = next((child for child in token.children if child.dep_ == "pobj"), None)
        if not pobj:
            continue

        head = token.head
        subject = _span_text(head)
        obj = _span_text(pobj)
        if subject and obj:
            relations.append(
                {
                    "subject": subject,
                    "relation": token.text.lower(),
                    "object": obj,
                    "evidence": evidence,
                }
            )
    return relations


def _find_subject(verb: Any) -> Any | None:
    for child in verb.children:
        if child.dep_ in {"nsubj", "nsubjpass", "csubj", "expl"}:
            return child
    for child in verb.lefts:
        if child.dep_ in {"nsubj", "nsubjpass", "csubj"}:
            return child
    return None


def _find_subject_in_ancestors(token: Any) -> Any | None:
    for ancestor in token.ancestors:
        subject = _find_subject(ancestor)
        if subject:
            return subject
    return None


def _find_object(verb: Any) -> Any | None:
    object_deps = {"dobj", "obj", "pobj", "attr", "oprd", "dative", "xcomp", "ccomp"}
    for child in verb.children:
        if child.dep_ in object_deps:
            return child
    for child in verb.children:
        if child.dep_ == "prep":
            pobj = next((grandchild for grandchild in child.children if grandchild.dep_ == "pobj"), None)
            if pobj:
                return pobj
    return None


def _span_text(token: Any | None) -> str:
    if token is None:
        return ""
    if token.dep_ in {"xcomp", "ccomp"}:
        return clean_text(" ".join(child.text for child in token.subtree))
    return clean_text(" ".join(child.text for child in token.subtree if child.dep_ not in {"punct"}))


def _resolve_subject(subject: str, speaker: str | None) -> str:
    if speaker and subject.lower() in FIRST_PERSON:
        return speaker
    return subject


def _verb_phrase(token: Any) -> str:
    auxiliaries = [child.text for child in token.lefts if child.dep_ in {"aux", "auxpass", "neg"}]
    phrase = " ".join(auxiliaries + [token.lemma_ or token.text])
    return clean_text(phrase)


def _has_parser(doc: Any) -> bool:
    return bool(doc) and doc.has_annotation("DEP")


def _split_speaker(sentence: str) -> tuple[str | None, str]:
    match = re.match(r"^\s*([A-Z][A-Za-z0-9_ .'-]{0,40})\s*:\s*(.+)$", sentence)
    if match:
        return clean_text(match.group(1)), clean_text(match.group(2))
    return None, sentence


def _extract_rule_based(sentences: list[str], markers: set[str]) -> str:
    matches: list[str] = []
    for sentence in sentences:
        _, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue
        lowered = content.lower()
        if any(_contains_marker(lowered, marker) for marker in markers):
            matches.append(sentence)
    return " ".join(matches[:3])


def _contains_marker(text: str, marker: str) -> bool:
    if " " in marker or "'" in marker:
        return marker in text
    return re.search(rf"\b{re.escape(marker)}\b", text) is not None


def _is_low_signal_content(content: str) -> bool:
    content = clean_text(content).replace("🙂", "")
    lowered = content.lower().rstrip(".!?").strip()
    if not lowered:
        return True
    if "<file_" in lowered or lowered.startswith("<") and lowered.endswith(">"):
        return True
    if lowered in LOW_SIGNAL_CONTENT:
        return True
    words = re.findall(r"[A-Za-z']+", lowered)
    if not words:
        return True
    if len(words) <= 2 and all(word in LOW_SIGNAL_CONTENT for word in words):
        return True
    return False


def _detect_emotions(sentences: list[str], nlp: Any) -> list[dict[str, Any]]:
    vader = _load_vader()
    results: list[dict[str, Any]] = []

    for sentence in sentences:
        speaker, content = _split_speaker(sentence)
        if _is_low_signal_content(content):
            continue
        tokens = {token.lower() for token in re.findall(r"[A-Za-z']+", content)}
        emotion_scores = {
            emotion: len(tokens & lexicon)
            for emotion, lexicon in EMOTION_LEXICON.items()
            if len(tokens & lexicon) > 0
        }

        polarity = "neutral"
        compound = 0.0
        if vader is not None:
            scores = vader.polarity_scores(content)
            compound = float(scores["compound"])
            if compound >= 0.2:
                polarity = "positive"
            elif compound <= -0.2:
                polarity = "negative"

        if not emotion_scores and polarity == "neutral":
            continue

        dominant_emotion = "neutral"
        if emotion_scores:
            dominant_emotion = max(emotion_scores, key=emotion_scores.get)

        characters = [speaker] if speaker else _sentence_people(nlp(content))
        results.append(
            {
                "sentence": sentence,
                "characters": characters,
                "emotion": dominant_emotion,
                "emotion_scores": emotion_scores,
                "polarity": polarity,
                "compound": round(compound, 3),
            }
        )

    return results[:12]


@lru_cache(maxsize=1)
def _load_vader():
    try:
        from nltk.sentiment import SentimentIntensityAnalyzer

        return SentimentIntensityAnalyzer()
    except Exception:
        return None


def _sentence_people(doc: Any) -> list[str]:
    return [clean_text(entity.text) for entity in doc.ents if entity.label_ == "PERSON"]
