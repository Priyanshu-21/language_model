# Model Layer: Combine Input Embedding + Attention Layer into one Model 
from data.input_embedding import InputEmbedding 
from models.self_attention import SelfAttention
import torch 
import torch.nn as nn 

class ModelLayer(nn.Module):
    def __init__(self, 
                 vocab_size, 
                 embedding_dim, 
                 context_length
                 ):
        super().__init__()
        self.embedding_layer = InputEmbedding(
            vocab_size = vocab_size, 
            embedding_dim = embedding_dim, 
            dropout = 0.1, 
            scale_embeddings = True
        )

        self.attention_layer = SelfAttention(
            embedding_dim = embedding_dim
        )

        # @ Output Layer: Liner layer to Regualize the Context vectors 
        self.output_layer = nn.Linear(
            embedding_dim, 
            vocab_size
        )

    # @ Connecting layer (Input embedding -> Attention -> Output Layer)
    def forward(self, input_ids):
        input_embeddings = self.embedding_layer(input_ids)

        # @ From attention block get only the context vectors 
        attention_output = self.attention_layer(input_embeddings)

        context_vectors = attention_output["context_vector"]

        # @ Pass into output layer to see the logits probablities 
        logits = self.output_layer(
            context_vectors 
        )        

        return {
            "input_embeddings": input_embeddings, 
            "context_vectors": context_vectors, 
            "attention_matrix": attention_output["attention_matrix"], 
            "logits": logits

        }
