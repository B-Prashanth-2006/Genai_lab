# Experiment 9 – Multimodal AI Application Integrating Text and Image Inputs

## Aim
To develop a multimodal AI application that processes both text and image inputs using a pre-trained vision-language model (BLIP) to perform image captioning and visual question answering.

## Objective
Understand how multimodal foundation models jointly encode visual and textual information into a shared representation space to perform cross-modal tasks.

## Software Requirements
- Python 3.9 or above
- Hugging Face `transformers`, `Pillow` libraries
- Pre-trained models: `Salesforce/blip-image-captioning-base`, `Salesforce/blip-vqa-base`
- Jupyter Notebook / VS Code

## Theory
Multimodal AI systems combine information from more than one modality — text and image — to perform tasks that neither modality could solve alone. BLIP (Bootstrapped Language-Image Pre-training) uses a vision encoder (Vision Transformer) to convert an image into visual features, and a text encoder/decoder to process language. Visual and textual representations are fused via cross-attention layers into a joint embedding space, enabling image captioning (generating a text description of an image) and Visual Question Answering (VQA).

## Algorithm
1. Load a pre-trained BLIP model and processor for image captioning.
2. Load an input image using PIL.
3. Pass the image through the processor and model to generate a caption.
4. Load a BLIP-VQA model and processor.
5. Provide the same image along with a natural-language question.
6. Generate and display the answer produced by the model.

## How to Run
```bash
pip install transformers pillow requests torch
python exp9_multimodal_ai.py
```

## Result
A multimodal AI application integrating text and image inputs was successfully developed using the BLIP model, performing both image captioning and visual question answering.
