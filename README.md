# Learning and Building Language Models

This repository is a hands-on learning space for understanding how language
models are put together. It explores the building blocks step by step: text
tokenization, embeddings, attention, next-token prediction, training, and
visualization. The examples are small educational experiments, not production
language models.

## Current project

The current focus is a small self-attention language-modeling exercise. It
tokenizes a short text sample, builds token and positional embeddings, applies
an attention layer, predicts the next token, and records cross-entropy loss
during training.

> **Current status:** The self-attention layer applies a causal mask, so each
> token can attend to itself and earlier tokens but not future tokens. The
> saved attention plots show this lower-triangular pattern. The self-attention
> guide also explains the training-loss plot and the limits of this small demo.

Read the [end-to-end self-attention guide](attention/self_attention/README.md)
for the architecture diagram, run instructions, and explanations of the
before- and after-training visualizations.

## Run the example

From the repository root, install the project dependencies and run the
experiment:

```bash
uv sync
uv run python attention/self_attention/main.py
```

The example currently selects CPU explicitly. See the self-attention guide for
the project structure, implementation details, and current limitations.