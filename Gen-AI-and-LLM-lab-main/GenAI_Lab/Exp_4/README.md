# Experiment 4 – Text Summarization and Question-Answering System Using Large Language Models

## Aim
To develop a text summarization system and a question-answering system using pre-trained Large Language Models (BART and DistilBERT).

## Objective
Understand abstractive summarization and extractive question-answering pipelines built on transformer encoder-decoder and encoder-only architectures respectively.

## Software Requirements
- Python 3.9 or above
- Hugging Face `transformers` library
- Pre-trained models: `facebook/bart-large-cnn` (summarisation), `distilbert-base-cased-distilled-squad` (QA)
- Jupyter Notebook / VS Code

## Theory
Text summarization condenses a long passage into a shorter version. BART uses an encoder-decoder architecture to generate a fluent abstractive summary. DistilBERT fine-tuned on SQuAD predicts the start and end token positions of the answer span within a context passage.

## Algorithm
1. Load the summarisation pipeline with BART.
2. Provide a long text passage and generate a summary with defined min/max length.
3. Load the question-answering pipeline with DistilBERT-SQuAD.
4. Provide a context passage and a natural-language question.
5. Run the QA pipeline to extract the answer span with a confidence score.
6. Display the summary and the answer.

## How to Run
```bash
pip install transformers torch
python exp4_summarization_qa.py
```

## Result
A text summarisation system using BART and a question-answering system using DistilBERT-SQuAD were successfully developed and tested on sample text.
