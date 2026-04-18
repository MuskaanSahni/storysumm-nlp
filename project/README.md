# Faithful Dialogue Summarization: Classical NLP + PEGASUS

This project demonstrates a non-LLM preprocessing pipeline for dialogue summarization. It extracts salient utterances and structured narrative facts with classical NLP, then feeds that context into PEGASUS for the final abstractive summary.

## Pipeline

```text
SAMSum Dialogue
-> Sentence Saliency (LexRank or TF-IDF)
-> Classical Narrative Decomposition (NER, dependency SRL-style SVO, OpenIE-style triples, rules, lexicon emotion)
-> Structured Context Construction
-> PEGASUS Summarization
-> Final Summary
```

No OpenAI API or LLM is used before PEGASUS. The decomposition step uses spaCy/NLTK/scikit-learn/networkx style classical NLP.

## Dataset

The default dataset is `knkarthick/samsum` from Hugging Face. Each example contains:

- `id`: unique dialogue id
- `dialogue`: messenger-style conversation
- `summary`: human-written reference summary

The default command runs the complete pipeline on the first `test` example. Use `--limit` to process more examples.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m spacy download en_core_web_sm
python -m nltk.downloader punkt punkt_tab stopwords vader_lexicon
```

The code includes fallbacks for missing NLTK data and a blank spaCy pipeline, but `en_core_web_sm` is strongly recommended because NER and dependency parsing are needed for the best structured extraction.

If you already installed a newer Transformers/NumPy stack, reinstall the pinned runtime before running PEGASUS:

```bash
pip install "transformers>=4.40.0,<4.46.0" "numpy>=1.23.0,<2.3.0" --force-reinstall
```

The default final summarizer is `avanishd/pegasus-finetuned-samsum`, a PEGASUS checkpoint fine-tuned for SAMSum-style dialogue summarization. You can choose a different PEGASUS checkpoint with an environment variable:

```bash
PEGASUS_MODEL=google/pegasus-cnn_dailymail python main.py
```

## Run

```bash
python main.py
```

By default this loads the real SAMSum test split from Hugging Face (`knkarthick/samsum`) and runs one example through the complete pipeline. Run more SAMSum examples with:

```bash
python main.py --split test --sample-index 0 --limit 5 --output-file outputs/samsum_results.jsonl
```

Run on your own SAMSum-style dialogue file:

```bash
python main.py --input-file path/to/dialogue.txt
```

Run the original built-in toy dialogue:

```bash
python main.py --sample-dialogue
```

Run only the classical NLP stages without loading PEGASUS:

```bash
python main.py --skip-summarization
```

Switch saliency methods:

```bash
python main.py --saliency-method tfidf
```

## Files

- `main.py`: End-to-end executable pipeline.
- `saliency.py`: LexRank and TF-IDF sentence saliency.
- `qa_decomposition.py`: NER, SRL-style SVO extraction, OpenIE-style relations, rules, and emotion detection.
- `context_builder.py`: Converts extracted facts into a readable PEGASUS context block.
- `summarizer.py`: PEGASUS baseline and guided summarization.
- `utils.py`: Text cleaning, tokenization, stopword removal, and similarity helpers.

## Notes

AllenNLP SRL is not required here because recent Python/PyTorch compatibility can be difficult in production installs. The implementation uses spaCy dependency parsing as the SRL-style alternative requested in the specification. If you need AllenNLP specifically, add it in a compatible Python environment and replace `_extract_svo_from_doc` with AllenNLP predicate frames.
