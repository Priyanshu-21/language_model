# Multi-Head Attention: Sequential and Weight-Split Approaches

This folder demonstrates two ways to calculate multi-head attention:

1. **Sequential per-head calculation** — each head owns its own attention
   projections and calculates its context vectors in turn.
2. **Weight-split calculation** — one set of larger query, key, and value
   projections calculates all heads together using batched tensor operations.

Both approaches use scaled dot-product attention with a causal mask. The
sequential example is in [`multi-head-attention.ipynb`](multi-head-attention.ipynb).
The weight-split implementation is the runnable Python project in this folder.

## Tensor shapes

Use the following notation:

- `B`: batch size
- `T`: sequence length
- `D`: input embedding size
- `H`: number of heads
- `Dh`: per-head feature size
- `Dout = H * Dh`: combined attention output size

Each head produces a context vector for every query token. For a query position
`i`, its context vector is the weighted sum of the value vectors:

```text
context[i] = sum_j attention_weights[i, j] * value[j]
```

The causal mask sets scores for future keys to negative infinity before softmax,
so those keys receive zero attention weight.

## Sequential per-head approach

In the notebook, `MultiHeadAttention` owns a `ModuleList` of independent
`CausalAttention` modules. Each head receives the same input embeddings, runs
its own query/key/value projections, and calculates its own context vectors.
The notebook uses a list comprehension to invoke the heads; this is equivalent
to iterating over them with a Python `for` loop:

```python
head_outputs = []
for head in self.heads:
    head_outputs.append(head(input_embedding))

concatenated_context = torch.cat(
    [output["context_vectors"] for output in head_outputs],
    dim=-1,
)
context_vectors = self.output_projection(concatenated_context)
```

For each head, the main tensor operations are:

```python
scores = query @ key.transpose(-2, -1)
scores = scores / (embedding_dim ** 0.5)
scores = scores.masked_fill(causal_mask, float("-inf"))
attention_weights = torch.softmax(scores, dim=-1)
context_vectors = dropout(attention_weights) @ value
```

For input shaped `[B, T, D]`, one head produces attention weights shaped
`[B, T, T]` and context vectors shaped `[B, T, D]`. Concatenating `H` head
outputs gives `[B, T, H * D]`; the notebook's learned output projection maps
that back to `[B, T, D]`.

The sequential implementation makes each head's projections and calculation
easy to inspect. Its Python-level loop invokes separate modules head by head.

## Weight-split approach

[`models/mha_attention.py`](models/mha_attention.py) projects the input into
queries, keys, and values with output size `Dout`, then reshapes each projection
to expose the head dimension. The heads are processed together in batched
matrix multiplications:

```python
query = self.w_q(input_embeddings).view(B, T, H, Dh).transpose(1, 2)
key = self.w_k(input_embeddings).view(B, T, H, Dh).transpose(1, 2)
value = self.w_v(input_embeddings).view(B, T, H, Dh).transpose(1, 2)

scores = query @ key.transpose(2, 3)              # [B, H, T, T]
scores = scores.masked_fill(causal_mask, -torch.inf)
attention_weights = torch.softmax(scores / (Dh ** 0.5), dim=-1)
head_contexts = attention_weights @ value          # [B, H, T, Dh]
context_vectors = head_contexts.transpose(1, 2).reshape(B, T, Dout)
```

The causal mask is registered once on the module and sliced to the current
sequence length. Dropout is applied to the combined context vectors. The
resulting `context_vectors` have shape `[B, T, Dout]` and are passed to the
vocabulary projection in [`models/model.py`](models/model.py).

This approach avoids a Python loop over heads and uses PyTorch's batched
operations to calculate all head scores and context vectors together. It is
the approach used by [`main.py`](main.py).

## How the implementations differ

The two examples share the attention pattern, but are not identical model
definitions:

| Detail | Sequential notebook | Weight-split Python implementation |
| --- | --- | --- |
| Query/key/value projections | Separate projections in each head | One larger projection per Q, K, and V, reshaped into heads |
| Attention weight shape | `[B, T, T]` per head | `[B, H, T, T]` for all heads |
| Head combination | Concatenation followed by a learned output projection | Transpose and reshape; no separate attention output projection |
| Dropout location | Applied to attention weights before multiplying by values | Applied after combining the head context vectors |
| Example training task | Synthetic embeddings with mean squared error | Token next-step prediction with cross-entropy |

Consequently, the sequential notebook is useful for learning the per-head
calculation, while the weight-split implementation is the folder's runnable
token-based training example. Their weights, dropout behavior, and training
objectives are different, so their outputs are not expected to match directly.

## Weight-split end-to-end code path

Run the training and visualization example from the repository root:

```bash
uv sync
uv run python attention/multi-head_attention/main.py
```

The main code path is:

1. [`data/dataset.py`](data/dataset.py) reads the sample text and encodes it
   with the GPT-2 tokenizer.
2. [`data/embeddings.py`](data/embeddings.py) creates token and positional
   embeddings with shape `[B, T, D]`.
3. [`models/mha_attention.py`](models/mha_attention.py) computes the
   weight-split multi-head attention weights and context vectors.
4. [`models/model.py`](models/model.py) projects the context vectors to
   vocabulary logits.
5. [`training/trainer.py`](training/trainer.py) shifts the token sequence to
   form next-token targets, computes cross-entropy loss, and updates the model.
6. [`visualization/`](visualization/) contains the attention and loss plots.

The runnable script uses four heads, input embedding size `3`, and combined
attention output size `12`, giving each head a feature size of `12 / 4 = 3`.
This compact setup illustrates the tensor operations; it is not a
production-scale language model.

## Weight-split visualizations

The saved attention plots show each head's attention matrix before and after
training. Rows are query positions, columns are key positions, and brighter
cells indicate larger attention weights. The causal mask keeps future-token
weights at zero in both plots.

### Attention weights before training

![Attention weights for each head before training](data/img/attention_weights_before_training.png)

### Attention weights after training

![Attention weights for each head after training](data/img/attention_weights_after_training.png)

### Training loss by epoch

The loss-history plot tracks cross-entropy loss over training epochs.

![Training loss history by epoch](data/img/loss_after_training.png)
