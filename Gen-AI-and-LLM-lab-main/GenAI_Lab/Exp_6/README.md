# Experiment 6 – Retrieval-Augmented Generation (RAG) System Using Vector Databases

## Aim
To build a Retrieval-Augmented Generation (RAG) system that retrieves relevant document chunks from a vector database and uses an LLM to generate grounded answers.

## Objective
Understand how embeddings, vector similarity search, and LLM generation are combined to reduce hallucination and answer questions using an external knowledge base.

## Software Requirements
- Python 3.9 or above
- `langchain`, `sentence-transformers`, `faiss-cpu` libraries
- Hugging Face `transformers` (for the generator LLM)
- Jupyter Notebook / VS Code

## Theory
RAG combines a retriever and a generator to answer queries using knowledge that may not be in the LLM's parameters. Documents are split into chunks, converted into dense vector embeddings, and stored in a vector database (FAISS). At query time, the question is embedded and a similarity search retrieves the top-k most relevant chunks, which are passed to the LLM as context.

## Algorithm
1. Collect and split source documents into smaller text chunks.
2. Generate vector embeddings for each chunk using a sentence-transformer model.
3. Store the embeddings in a FAISS vector index.
4. Embed the incoming user query using the same embedding model.
5. Perform similarity search to retrieve the top-k most relevant chunks.
6. Construct a prompt combining the retrieved chunks and the query.
7. Pass the prompt to an LLM to generate the final grounded answer.

## How to Run
```bash
pip install sentence-transformers faiss-cpu transformers torch
python exp6_rag_system.py
```

## Result
A Retrieval-Augmented Generation system was successfully implemented using FAISS as the vector database, producing answers grounded in retrieved document context.
