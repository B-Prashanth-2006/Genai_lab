# Experiment 2 – Prompt Engineering Techniques for Content Generation, Reasoning and Task Automation

## Aim
To implement zero-shot, one-shot, few-shot, and chain-of-thought prompting techniques for content generation, reasoning, and task automation using a Large Language Model.

## Objective
Understand how the structure and content of a prompt influences LLM output quality, and practically apply different prompting strategies without modifying model weights.

## Software Requirements
- Python 3.9 or above
- OpenAI Python SDK / Hugging Face transformers
- Valid API key (if using OpenAI/Gemini) or a local pipeline model
- Jupyter Notebook / VS Code

## Theory
Prompt engineering is the practice of designing the input text given to an LLM to elicit the most accurate and useful response. Zero-shot prompting uses only instructions; few-shot prompting provides example input-output pairs; Chain-of-Thought (CoT) prompting encourages the model to reason step-by-step.

## Algorithm
1. Define the task to be solved.
2. Construct a zero-shot prompt containing only the instruction and query.
3. Construct a few-shot prompt containing 2-3 example input-output pairs.
4. Construct a chain-of-thought prompt asking the model to "think step by step".
5. Send each prompt to the LLM and record the response.
6. Compare the outputs for correctness and quality.

## How to Run
```bash
pip install transformers torch
python exp2_prompt_engineering.py
```

## Result
Zero-shot, few-shot, and chain-of-thought prompting techniques were successfully implemented, and their impact on content generation and reasoning accuracy was analysed and compared.
