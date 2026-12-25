# Model Layer to combine: Input Embeddings, Attentions and Output layer together to produce logits 
import torch 
import torch.nn as nn 
from data.embeddings import InputEmbeddings
from models.mha_attention import MultiHeadAttention

class ModelLayer(nn.Module):
    def __init__(self, 
                 vocab_size: int, 
                 context_length: int, 
                 embedding_dim: int, 
                 d_out: int, 
                 num_heads: int, 
                 dropout: float = 0.01):
        super().__init__()

        # @ Initialization of Embedding Layer, Attention & Output layer 
        self.input_embeddings_layer = InputEmbeddings(
            vocab_size = vocab_size, 
            context_length = context_length,
            embedding_dim = embedding_dim, 
            scale_embeddings = True, 
            dropout = dropout
        )

        self.attention_layer = MultiHeadAttention(
            context_length = context_length,
            d_in = embedding_dim, 
            d_out = d_out,
            num_heads = num_heads, 
            dropout = dropout, 
            qkv_bias = False
        )

        # @ Output Layer: Giving logits shape: (context_length, vocab_size)
        self.output_layer = nn.Linear(d_out, vocab_size, bias = False)


    def forward(self, input_ids: torch.Tensor) -> dict[str, torch.Tensor]: 
        # 1. Pass input_ids into embedding layer to get input embeddings
        # Shape: (batch, num_tokens, d_in) 
        input_embeddings = self.input_embeddings_layer(input_ids)

        # 2. Pass input_emb to attention layer to get enriched context vectors 
        attention_layer = self.attention_layer(input_embeddings)

        # 3. Pass context_vectors to get logits 
        logits = self.output_layer(attention_layer['context_vectors'])

        return {
            "input_embeddings": input_embeddings,
            "attention_weight": attention_layer['attention_weight'],
            "context_vectors": attention_layer['context_vectors'], 
            "logits": logits
        }