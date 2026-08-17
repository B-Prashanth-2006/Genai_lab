# Experiment 1 – Text Generation Using Pre-Trained Foundation Models

## Aim
To develop a text generation application using a pre-trained foundation model (GPT-2) with the Hugging Face Transformers library.

## Objective
Understand how pre-trained foundation models generate coherent text from a given prompt, and explore decoding strategies such as greedy search, sampling, and top-k / top-p (nucleus) sampling.

## Software Requirements
- Python 3.9 or above
- Hugging Face `transformers` library (`pip install transformers`)
- PyTorch (`pip install torch`)
- Google Colab / Jupyter Notebook / VS Code

## Theory
A foundation model is a large neural network pre-trained on massive amounts of text data in a self-supervised manner. GPT-2 is a decoder-only transformer model that predicts the next token in a sequence given all previous tokens. The Hugging Face `pipeline` API abstracts tokenisation, model loading, and decoding.

## Algorithm
1. Install and import the transformers library.
2. Load a pre-trained text-generation pipeline with GPT-2.
3. Provide an input prompt string.
4. Set generation parameters – `max_length`, `num_return_sequences`, `temperature`, `top_k`, `top_p`.
5. Call the pipeline on the prompt to generate text.
6. Display and analyse the generated output.

## How to Run
```bash
pip install transformers torch
python exp1_text_generation.py
```

## Result
A text generation application using the pre-trained GPT-2 foundation model was successfully developed, and coherent text was generated from a given prompt using sampling-based decoding strategies.
