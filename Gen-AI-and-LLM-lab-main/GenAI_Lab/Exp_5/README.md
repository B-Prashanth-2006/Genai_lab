# Experiment 5 – Sentiment Analysis and Document Classification Using Foundation Models

## Aim
To perform sentiment analysis and multi-class document classification using pre-trained foundation models.

## Objective
Understand how foundation models fine-tuned for classification tasks, and zero-shot classification models based on Natural Language Inference (NLI), can categorise text without task-specific training.

## Software Requirements
- Python 3.9 or above
- Hugging Face `transformers` library
- Pre-trained models: `distilbert-base-uncased-finetuned-sst-2-english` (sentiment), `facebook/bart-large-mnli` (zero-shot classification)
- Jupyter Notebook / VS Code

## Theory
Sentiment analysis classifies text by emotional tone (Positive/Negative). Zero-shot classification models such as BART-large-MNLI treat classification as an NLI problem; each candidate label becomes a hypothesis and the model outputs entailment probabilities, enabling classification into unseen categories without any fine-tuning.

## Algorithm
1. Load the sentiment-analysis pipeline with a fine-tuned foundation model.
2. Pass sample review sentences to the pipeline and record sentiment + score.
3. Load the zero-shot-classification pipeline with BART-large-MNLI.
4. Define a document and a list of candidate category labels.
5. Run zero-shot classification to obtain the probability for each label.
6. Display sentiment results and the top predicted document category.

## How to Run
```bash
pip install transformers torch
python exp5_sentiment_classification.py
```

## Result
Sentiment analysis and zero-shot document classification were successfully performed using pre-trained foundation models, correctly identifying sentiment polarity and document category.
