# Input Embeddings: Token Embedding + Positional Embeddings 
import torch.nn as nn 
import torch 
import math 

class TokenEmbedding(nn.Module):
    def __init__(self, 
                 vocab_size: int, 
                 embedding_dim: int):
        super().__init__()
        self.vocab_size = vocab_size
        self.embedding_dim = embedding_dim

        # @ Define Embedding Layer 
        self.embedding_layer = nn.Embedding(vocab_size, embedding_dim)

    def forward(self, input_ids):

        if (input_ids.dtype != torch.long):
            raise TypeError('Input Token ids should be of type long')

        return self.embedding_layer(input_ids)

# @ Class without any Trainable Parameters 
# Sine: - Odd column index, cosine even column Index 
class PositionalEncoding(nn.Module):
    def __init__(self, 
                 context_length: int, 
                 embedding_dim: int):
        super().__init__()
        self.context_length = context_length # Number of tokens in model to lookup 
        self.embdding_dim = embedding_dim

        # @ Create a column matrix with length of token_id's in column aligned 
        positions = torch.arange(
            context_length, 
            dtype = torch.float32
        ).unsqueeze(1)

        # @ Define the division term 
        div_term = torch.exp(
             torch.arange(
                  0, 
                  embedding_dim,
                  2, 
                  dtype = torch.float32
             ) * -math.log(10000.0) / embedding_dim
        )

        # @ Define empty pe matrix for filling the sine & cosine value 
        pe = torch.zeros(context_length, embedding_dim, dtype = torch.float32)

        # @ Even Positions Sine; Odd Positions Cosine
        pe[:, 0::2] = torch.sin(positions / div_term) # PyTorch BroadCasting

        pe[:, 1::2] = torch.cos(positions / div_term[: embedding_dim // 2])

        # @ Adding batch dimension in the token embedding matrix 
        pe = pe.unsqueeze(0) # (batch, num_tokens, embedding_dims)


        # @ Register_buffer to make sure that this parameter is un-trainable during training
        self.register_buffer(
             "positional_encoding", 
             pe
        )


    def forward(self, token_embedding: nn.Embedding):
        context_length = token_embedding.shape[-2]

        if (context_length > self.context_length):
             raise ValueError(f"Token length cannot be greater than {self.context_length}")

        positional_encoding = self.positional_encoding[:, :context_length, :]

        return positional_encoding


class InputEmbeddings(nn.Module):
    def __init__(self, 
                 vocab_size: int, 
                 context_length: int,
                 embedding_dim: int, 
                 scale_embeddings: bool = True, 
                 dropout: float = 0.01):
        super().__init__()

        self.embedding_dim = embedding_dim
        self.scale_embeddings = scale_embeddings 

        # @ Define Token Embedding, Positional Encoding Layers defination 
        self.token_embedding = TokenEmbedding(
            vocab_size = vocab_size, 
            embedding_dim = embedding_dim
        )

        self.positional_encoding = PositionalEncoding(
            context_length = context_length, 
            embedding_dim = embedding_dim
        )

        self.dropout = nn.Dropout(dropout) # scaling (1 / 1 - 0.01) = 1.11 * number 

    def forward(self, tokens: torch.Tensor):
        # @ tokens --> TokenEmbedding + PositionalEncoding = Input Embedding 
        vector_embeddings = self.token_embedding(tokens)

        # @ if scale embedding is true then normalize or scale vector embeddings 
        if self.scale_embeddings: 
            vector_embeddings = vector_embeddings * math.sqrt(self.embedding_dim)


        positional_encodings = self.positional_encoding(vector_embeddings)

        input_embeddings = vector_embeddings + positional_encodings

        # @ apply dropout for input_embedding layer for regularization (reduce: overfitting)
        input_embeddings = self.dropout(input_embeddings)

        return input_embeddings
        
