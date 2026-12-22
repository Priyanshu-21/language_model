import torch 
import torch.nn as nn 
import math 

class TokenEmbedding(nn.Module):
    def __init__(self, vocab_size: int, embedding_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim
        self.embedding = nn.Embedding(
            num_embeddings = vocab_size,
            embedding_dim = embedding_dim
        )

    #@ Make Parameter to be trained during backpropagation
    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        # Check if input_id's are in long or float format or not 
        if (input_ids.dtype != torch.long):
            raise TypeError("Input Id's should be in long point numbers.")

        token_embedding = self.embedding(input_ids)

        return token_embedding

class PositionalEmbedding(nn.Module):
    def __init__(self, embedding_dim: int, context_length: int = 512): 
        super().__init__()
        self.embedding_dim = embedding_dim
        self.context_length = context_length

        # Create Positional Indexes & arrange it row-wise
        positions = torch.arange(
            context_length,
            dtype = torch.float32
        ).unsqueeze(1)

        # Generate div_term to edit the positions 
        div_term = torch.exp(
            torch.arange(
                0,
                embedding_dim,
                2,
                dtype= torch.float32
            ) * -math.log(10000.0) / embedding_dim
        )

        # Generating empty positional matrices to fill position
        pe = torch.zeros(
            context_length,
            embedding_dim
        )

        # Even position as sine and odd as cosine (adding in column)
        pe[:, 0::2] = torch.sin(positions * div_term)

        pe[:, 1::2] = torch.cos(
            positions * div_term[: embedding_dim // 2]
        )

        # Add batch dimension as  1st dim 
        pe = pe.unsqueeze(0)

        # Add matrix as un-trainable using register buffer 
        self.register_buffer(
            "positional_encoding", 
            pe
        )

    def forward(self, input: torch.Tensor) -> torch.Tensor:
        seq_length = input.size(1) # Get column size 

        # check if seq_length is greater than max_context_length 
        if (seq_length > self.context_length):
            raise ValueError(f'Input Sequence length should be less than {self.context_length}')

        # Generate a positional embedding matrix 
        # (batch, no. of inputs, feature_dims)
        positional_embedding = self.positional_encoding[:, :seq_length, :]

        return positional_embedding.to(dtype= input.dtype)


class InputEmbedding(nn.Module):
    def __init__(self, 
                 vocab_size: int, 
                 embedding_dim: int,
                 context_length: int = 512,
                 dropout: int = 0.01, 
                 scale_embeddings: bool = True):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.scale_embeddings = scale_embeddings

        # Vector or Token Embding class initialization
        self.token_embedding = TokenEmbedding(
            vocab_size = vocab_size,
            embedding_dim = embedding_dim
        )

        # Positional Embedding or Encoding initialization 
        self.positional_encoding = PositionalEmbedding(
            embedding_dim = embedding_dim,
            context_length = context_length
        )

        self.dropout = nn.Dropout(dropout)

    def forward(self, input_ids):
        # 1. Convert input_id to token_embedding 
        token_emb = self.token_embedding(input_ids)

        # 2. Scale token_embeddings if true 
        if self.scale_embeddings:
            token_emb = token_emb * math.sqrt(self.embedding_dim)

        # 3. Positional Embedding 
        positional_embedding = self.positional_encoding(token_emb)

        # 4. Input Embedding = Token + Positional Embedding 
        input_embedding = token_emb + positional_embedding

        # 5. Apply Dropout for Regularization 
        input_embedding = self.dropout(input_embedding)

        return input_embedding
        