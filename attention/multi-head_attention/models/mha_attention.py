# End to End Implemenation of Multi-Head attention using Weight Split approach 
import torch 
import torch.nn as nn 

class MultiHeadAttention(nn.Module):
    def __init__(self, 
                 context_length: int,
                 d_in: int, 
                 d_out: int, 
                 num_heads: int, 
                 dropout: float = 0.01, 
                 qkv_bias: bool = False):
        super().__init__()
        # Initialize configuration parameters 
        self.d_out = d_out
        self.num_heads = num_heads 

        # @ Check if d_out / num_head is 100% divisible to get head_dim 
        if (d_out % num_heads) != 0:
            print(d_out / num_heads)
            raise ValueError('Output Dimension is not perfectly divisible by number of heads')

        self.head_dims = d_out // num_heads

        # @ Initialize query, key, value trainable layers 
        self.w_q = nn.Linear(d_in, d_out, bias = qkv_bias)
        self.w_k = nn.Linear(d_in, d_out, bias = qkv_bias)
        self.w_v = nn.Linear(d_in, d_out, bias = qkv_bias)

        # @ Untrainable: Register buffer for mask bool matrix 
        self.register_buffer(
            'mask', 
            torch.triu(
                torch.ones(context_length, context_length), 
                diagonal = 1 # Above 1 diagonal position 
            ).bool()
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, input_embeddings: torch.Tensor) -> dict[str, torch.Tensor]: 

        batch, num_tokens, d_in = input_embeddings.shape

        # Define: Generate Query, Key & Value matrices
        # size: (batch, num_tokens, d_out) 
        query = self.w_q(input_embeddings)
        key = self.w_k(input_embeddings)
        value = self.w_v(input_embeddings)

        # @ Converting these matrices in-terms of num_heads & head_dim (matrix split)
        query = query.view(batch, num_tokens, self.num_heads, self.head_dims)
        key = key.view(batch, num_tokens, self.num_heads, self.head_dims)
        value = value.view(batch, num_tokens, self.num_heads, self.head_dims)

        # @ Re-Group (num_tokens & head_dims) for query and key matrices 
        # We want to group matrices based on the number of heads instead of tokens 
        # Size: (batch, num_heads, num_tokens, head_dims)
        query = query.transpose(1, 2)
        key = key.transpose(1, 2)
        value = value.transpose(1, 2)

        # @ Calculate Attention scores 
        # Q: (b, n_h, n_t, h_d) * K: (b, n_h, h_d, n_t) --> (batch, num_heads, n_q_t, n_k_t)
        attention_scores = query @ key.transpose(2, 3)

        # @ apply masking in the attention scores (Casual masking)
        masked_attention = attention_scores.masked_fill_(
            self.mask[:num_tokens, :num_tokens], -torch.inf
        )

        # @ Calculate: Attention matrix 
        attention_weight = torch.softmax(
            masked_attention / key.shape[-1] ** 0.5, dim = -1 # Along row
        )

        # Calculate: Context Vectors 
        # (batch, num_heads, n_q_t, n_k_t) * (b, n_h, n_t, h_d) = (b, n_h, n_t, h_d)
        context_vectors = attention_weight @ value

        # Group context vectors interms of number of tokens 
        context_vectors = context_vectors.transpose(1, 2)

        # @ Get combined context vectors (batch, num_tokens, d_out = num_head * head_dims)
        # context_vectors = context_vectors.contiguous().view(batch, num_tokens, self.num_heads * self.head_dims)
        context_vectors = context_vectors.reshape(batch, num_tokens, self.num_heads * self.head_dims)

        # @ Apply dropout with scalling the values 
        context_vectors = self.dropout(context_vectors)

        return {
            "input_embeddings": input_embeddings,
            "attention_weight": attention_weight, 
            "context_vectors": context_vectors
        }

