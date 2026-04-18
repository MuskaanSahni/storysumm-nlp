"""PEGASUS summarization utilities."""

from __future__ import annotations

from functools import lru_cache

from utils import clean_text


DEFAULT_MODEL_NAME = "google/pegasus-xsum"
MAX_INPUT_TOKENS = 512
CHUNK_STRIDE = 64


class PegasusSummarizer:
    """Lazy PEGASUS wrapper with chunking for long dialogues."""

    def __init__(self, model_name: str = DEFAULT_MODEL_NAME) -> None:
        self.model_name = model_name
        try:
            import torch

            self._disable_optional_torchvision()
            from transformers import PegasusForConditionalGeneration, PegasusTokenizer

            self._torch = torch
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
            self.tokenizer = PegasusTokenizer.from_pretrained(model_name)
            self.model = PegasusForConditionalGeneration.from_pretrained(model_name).to(self.device)
            self.model.eval()
        except ImportError as exc:
            raise RuntimeError(
                "Unable to import PEGASUS dependencies. Install requirements.txt "
                f"before running summarization. Original error: {exc}"
            ) from exc
        except Exception as exc:
            raise RuntimeError(
                "Unable to load PEGASUS. Install dependencies and ensure the "
                f"'{model_name}' model is available locally or downloadable."
            ) from exc

    @staticmethod
    def _disable_optional_torchvision() -> None:
        """Prevent text-only PEGASUS imports from loading broken torchvision installs.

        Recent Transformers versions may import shared image utilities while
        importing text models. If an old or incompatible torchvision package is
        present, that optional import can break PEGASUS even though this project
        never uses vision features.
        """
        try:
            import transformers.utils as tf_utils
            import transformers.utils.import_utils as import_utils

            if hasattr(import_utils.is_torchvision_available, "cache_clear"):
                import_utils.is_torchvision_available.cache_clear()
            if hasattr(import_utils.is_torchvision_v2_available, "cache_clear"):
                import_utils.is_torchvision_v2_available.cache_clear()

            import_utils.is_torchvision_available = lambda: False
            import_utils.is_torchvision_v2_available = lambda: False
            tf_utils.is_torchvision_available = lambda: False
            tf_utils.is_torchvision_v2_available = lambda: False
        except Exception:
            return

    def summarize(
        self,
        text: str,
        max_length: int = 80,
        min_length: int = 18,
        num_beams: int = 5,
    ) -> str:
        text = clean_text(text)
        if not text:
            return ""

        input_ids = self.tokenizer(text, add_special_tokens=True, truncation=False)["input_ids"]
        if len(input_ids) <= MAX_INPUT_TOKENS:
            return self._generate(text, max_length=max_length, min_length=min_length, num_beams=num_beams)

        chunk_summaries = [
            self._generate(chunk, max_length=70, min_length=15, num_beams=num_beams)
            for chunk in self._chunk_text_by_tokens(input_ids)
        ]
        combined = clean_text(" ".join(summary for summary in chunk_summaries if summary))
        if not combined:
            return ""
        if len(self.tokenizer(combined, add_special_tokens=True, truncation=False)["input_ids"]) <= MAX_INPUT_TOKENS:
            return self._generate(combined, max_length=max_length, min_length=min_length, num_beams=num_beams)
        return clean_text(combined)

    def _generate(self, text: str, max_length: int, min_length: int, num_beams: int) -> str:
        inputs = self.tokenizer(
            text,
            max_length=MAX_INPUT_TOKENS,
            truncation=True,
            padding="longest",
            return_tensors="pt",
        ).to(self.device)

        with self._torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_length=max_length,
                min_length=min_length,
                num_beams=num_beams,
                length_penalty=1.0,
                no_repeat_ngram_size=3,
                early_stopping=True,
            )

        return clean_text(self.tokenizer.decode(output_ids[0], skip_special_tokens=True))

    def _chunk_text_by_tokens(self, input_ids: list[int]) -> list[str]:
        chunks: list[str] = []
        step = max(1, MAX_INPUT_TOKENS - CHUNK_STRIDE)
        for start in range(0, len(input_ids), step):
            chunk_ids = input_ids[start : start + MAX_INPUT_TOKENS]
            if not chunk_ids:
                continue
            chunks.append(self.tokenizer.decode(chunk_ids, skip_special_tokens=True))
            if start + MAX_INPUT_TOKENS >= len(input_ids):
                break
        return chunks


@lru_cache(maxsize=1)
def _get_summarizer(model_name: str = DEFAULT_MODEL_NAME) -> PegasusSummarizer:
    return PegasusSummarizer(model_name=model_name)


def summarize_baseline(text: str) -> str:
    """Summarize raw dialogue with PEGASUS."""
    return _get_summarizer().summarize(text)


def summarize_with_context(text: str, context: str) -> str:
    """Summarize dialogue guided by structured classical NLP context."""
    prompt = f"Context:\n{clean_text(context)}\n\nDialogue:\n{clean_text(text)}"
    return _get_summarizer().summarize(prompt)
