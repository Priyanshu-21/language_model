# Self-Attention Attention method 
import torch
import torch.nn as nn

class SelfAttention(nn.Module):
    def __init__(self, embedding_dim: int):
        super().__init__()
        self.embedding_dim = embedding_dim
        self.w_q = nn.Linear(embedding_dim, embedding_dim, bias = False)
        self.w_k = nn.Linear(embedding_dim, embedding_dim, bias = False)
        self.w_v = nn.Linear(embedding_dim, embedding_dim, bias = False)

    # @ Converting query, key, value matrices and converting them into context vectors 
    def forward(self, input_emb) -> torch.Tensor: 
        query = self.w_q(input_emb)
        key = self.w_k(input_emb)
        value = self.w_v(input_emb)

        # @ Matrix multiplication 
        attention_scores = query @ key.transpose(-2, -1) # shape: (batch, feature, feature)

        # Casual Attention: ristrict query to see future keys 
        length = attention_scores.shape[-1]
        # upper triangular matrix with values as 1 upper the diagonal 
        mask = torch.triu(torch.ones(length, length, device = input_emb.device), diagonal = 1)

        masked_scores = attention_scores.masked_fill_(mask.bool(), -torch.inf)

        attention_matrix = torch.softmax(masked_scores / key.shape[-1] ** 0.5, dim = -1)

        # @ Context Vectors from attention matrix 
        context_vectors = attention_matrix @ value

        # @ Output each components for visualization
        return {
            "query": query, 
            "key": key, 
            "value": value, 
            "attention_score": attention_scores,
            "attention_matrix": attention_matrix, 
            "context_vector": context_vectors
        }
