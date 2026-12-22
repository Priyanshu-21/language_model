# Self-Attention Language Model: End-to-End Guide

This directory contains a small, educational next-token prediction experiment.
It demonstrates how text is converted into token IDs, how token and position
embeddings are combined, how self-attention creates context vectors, and how a
model can be trained with cross-entropy loss.

This is **not a pretrained language model** and it does not learn general
language from a large corpus. The GPT-2 tokenizer is used only to split the
sample text into token IDs; the model weights are initialized locally and
trained on the one short sentence in `data/input.txt`.

## Architecture at a glance

```mermaid
flowchart TD
    A["Sample text<br/>data/input.txt"] --> B["GPT-2 BPE tokenizer<br/>tiktoken"]
    B --> C["Token IDs<br/>[batch, sequence]"]

    C --> D["Learned token embeddings<br/>nn.Embedding"]
    C --> E["Sinusoidal positional encodings"]
    D --> F["Scale token embeddings<br/>and add positions"]
    E --> F
    F --> G["Dropout"]

    G --> H["Learned linear projections<br/>Q, K, V"]
    H --> I["Attention scores<br/>Q × Kᵀ / √d"]
    I --> J["Causal mask<br/>blocks future positions"]
    J --> K["Softmax attention weights"]
    K --> L["Context vectors<br/>attention weights × V"]

    L --> M["Linear vocabulary projection"]
    M --> N["Next-token logits"]
    C --> O["Shift token IDs by one<br/>next-token targets"]
    N --> P["Cross-entropy loss"]
    O --> P
    P --> Q["Backpropagation + Adam update"]
    Q --> H
    Q --> D
    Q --> M
```

The current configuration uses a vocabulary size of 50,257, an embedding
dimension of 3, a maximum context length of 512, Adam with a learning rate of
0.001, and a default of 500 training epochs. The three-dimensional embedding
size makes it easy to draw the vectors, but is far smaller than a useful
language-model representation.

## What happens when you run it

1. `data/dataset.py` reads the first text entry in `data/input.txt` and encodes
   it with the GPT-2 BPE tokenizer from `tiktoken`.
2. `data/input_embedding.py` looks up a trainable vector for each token,
   scales it by the square root of the embedding dimension, adds a fixed
   sinusoidal position vector, and applies dropout.
3. `models/self_attention.py` projects each embedding into query, key, and
   value vectors. It computes scaled dot-product attention, masks future
   positions, and combines the value vectors using the resulting attention
   weights.
4. `models/model_layer.py` maps each context vector to vocabulary-sized
   logits.
5. `trainings/trainer.py` uses all but the final input token as model input and
   all but the first token as the next-token targets. Cross-entropy compares
   the logits to these targets; backpropagation and Adam update the model.
6. The visualization helpers show embeddings, attention weights, and the loss
   history.

The main code paths are:

- [`main.py`](main.py) — builds the model, runs the visualizations, and starts
  training.
- [`data/dataset.py`](data/dataset.py) and
  [`data/input.txt`](data/input.txt) — sample text and tokenization.
- [`data/input_embedding.py`](data/input_embedding.py) — token and positional
  embeddings.
- [`models/self_attention.py`](models/self_attention.py) —
  query/key/value attention.
- [`models/model_layer.py`](models/model_layer.py) — combines the embedding,
  attention, and vocabulary projection layers.
- [`trainings/trainer.py`](trainings/trainer.py) — shifted targets,
  cross-entropy, optimizer, and loss history.
- [`visualization/`](visualization/) — plotting helpers.

## Run the experiment

From the repository root:

```bash
uv sync
uv run python attention/self_attention/main.py
```

The script opens Matplotlib figures interactively. It currently chooses CPU
explicitly in `main.py`; using CUDA requires a PyTorch build that supports the
installed GPU. The saved plot examples below are in [`img/`](img/).

## Understanding the saved plots

### Token embeddings before training

![Token embeddings before training](img/token_embedding_before_training.png)

Each marker represents one token **position** in the sample; the three axes
are the three embedding coordinates. These vectors start from random learned
embedding weights, with positional encodings added. Their initial positions
are not meaningful semantic relationships, and nearby points should not be
read as proof that two words have similar meanings. The labels `Token 0`,
`Token 1`, and so on are positions, not the decoded text.

### Context vectors before training

![Context vectors before training](img/context_vecs_before_training.png)

These are the vectors produced after the initial, untrained attention layer.
Each is a weighted combination of projected value vectors. The points can
look more compressed or clustered than the input embeddings because they have
passed through learned projections and attention. At this stage, those
projections are random, so the shape is not evidence of learned language
structure.

### Attention weights before training

![Attention weights before training](img/attention_weights_before_training.png)

Rows are query positions and columns are key positions. A brighter cell means
that query assigned a larger attention weight to that key. Each row is
normalized by softmax, so its weights sum to approximately one.

Cells strictly above the diagonal represent future positions and are dark
(weight zero). The first query can attend only to `T0`; each later query can
attend to itself and earlier keys. The weights on and below the diagonal are
not yet learned language rules here: this figure is from the untrained model.

### Token embeddings and context vectors after training

![Token embeddings and context vectors after training](img/compare_embeddings_after_training.png)

This comparison is generated after training. The left panel shows the token
embeddings; the right panel shows the context vectors after attention. The
attention layer transforms the representations, so the points can occupy a
different region or appear more tightly grouped. The axes in the two panels
are scaled independently, so compare the overall patterns rather than treating
matching coordinates as directly comparable distances. The unused lower area
is a subplot-layout artifact, not missing model output.

### Attention weights after training

![Attention weights after training](img/attention_weights_after_training.png)

The matrix remains lower triangular after training, so future positions stay
blocked. Some queries now put more weight on particular earlier keys; for
example, several rows have brighter cells around `T2` or `T6`. This shows that
training changed the attention distribution for this sample. It does **not**
show that the model learned a general linguistic rule: it has only seen one
short sentence.

### Training loss

![Training loss after training](img/entropy_loss_after_training.png)

The curve trends down over the 500 epochs, from roughly 10.8 to around 2.7,
which indicates that the model is fitting the next-token targets in this
training sentence. The short-term spikes are expected in part because dropout
is active while training and the plotted loss is measured on each training
step. A lower training loss on this one sentence does not demonstrate that
the model generalizes or can generate good text.

## How causal masking works

The attention scores have shape `[batch, sequence, sequence]`.
`models/self_attention.py` takes the sequence length from
`attention_scores.shape[-1]`, constructs an upper-triangular mask, and fills
future-token scores with negative infinity before applying softmax:

```python
length = attention_scores.shape[-1]
mask = torch.triu(torch.ones(length, length, device=input_emb.device), diagonal=1)
masked_scores = attention_scores.masked_fill(mask.bool(), -torch.inf)
attention_weights = torch.softmax(masked_scores / (key.shape[-1] ** 0.5), dim=-1)
```

The negative-infinity scores become zero attention weights after softmax. Thus
the heatmap is lower triangular: a token can use its own position and prior
context, but cannot look ahead at its prediction target.

## Scope and learning notes

- The data is one short sentence, so the exercise demonstrates mechanics, not
  generalization. A falling training loss on this sample would not establish
  that the model can generate coherent text.
- Embedding dimension 3 is selected for 3D plots, not because it is a
  practical model size.
- The model is a compact single-head self-attention block with a vocabulary
  projection. It is not a full GPT-style stack: it has no multiple transformer
  blocks, multi-head attention, layer normalization, residual connections, or
  large-scale dataset.
- The causal mask is applied before softmax, and the saved attention heatmaps
  reflect this by showing zero weights above the diagonal.
