# Experiment 3 – Conversational AI Chatbot Using Transformer-Based Language Models

## Aim
To build a conversational AI chatbot capable of holding a multi-turn dialogue using a transformer-based language model (DialoGPT).

## Objective
Understand how transformer decoder models maintain conversational context across multiple turns using dialogue history encoding, and implement a simple interactive chatbot.

## Software Requirements
- Python 3.9 or above
- Hugging Face `transformers` and `torch` libraries
- Pre-trained model: `microsoft/DialoGPT-medium`
- Jupyter Notebook / VS Code

## Theory
Conversational AI chatbots use transformer-based language models trained on large volumes of dialogue data. DialoGPT is a GPT-2-based model fine-tuned on Reddit conversation threads. Context is maintained by concatenating the current user input with the previous conversation turns before generating a response.

## Algorithm
1. Load the DialoGPT tokenizer and model.
2. Initialise an empty chat-history tensor.
3. In a loop, accept user input and encode it, appending an end-of-sentence token.
4. Concatenate the new input with the existing chat history.
5. Generate a response from the model using the combined history as context.
6. Decode and display only the newly generated tokens as the bot's reply.
7. Update the chat history and repeat for the next turn.

## How to Run
```bash
pip install transformers torch
python exp3_chatbot.py
```

## Result
A multi-turn conversational chatbot was successfully built using the transformer-based DialoGPT model, capable of retaining dialogue context across turns.
