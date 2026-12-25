# Learning and Building Language Models

This repository is a hands-on learning space for understanding how language
models are put together. It explores the building blocks step by step: text
tokenization, embeddings, attention, next-token prediction, training, and
visualization. The examples are small educational experiments, not production
language models.

## Attention approaches

- [Self-attention: end-to-end guide](attention/self_attention/README.md)
- [Multi-head attention: sequential loop and weight-split approaches](attention/multi-head_attention/README.md)

## Run the example

From the repository root, install the project dependencies and run the
experiment:

```bash
uv sync
uv run python attention/self_attention/main.py
```