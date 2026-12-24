# Implementation of multi-Head Attention Using matrices Split approach 
from pathlib import Path
import pandas as pd 
import torch 
from data.dataset import Dataset
from data.embeddings import PositionalEncoding

def multihead_attention():
    # 1. Load input_data and convert into token_id's  
    dataset = Dataset()
    input_rows = dataset.prepare_data()
    input_text = '\n'.join(input_rows)
    token_ids = dataset.convert_data(input_text)

    # @ convert them into tensors & arrange row wise
    tokens = torch.tensor(token_ids, dtype = torch.long).unsqueeze(0)

    # 2. Configure parameters 
    vocab_size = 50257 # Chatgpt-2: vocab limit size 
    context_length = 512
    d_in = 3 # Embedding or Feature dims 
    d_out = 12 # Attention output dimension
    num_heads = 4 # number of heads in attention block

    input_embeddings = torch.tensor([
                    [0.72, 0.45, 0.31],
                    [0.75, 0.20, 0.50],
                    [0.30, 0.80, 0.40],
                    [0.80, 0.35, 0.60],
                    [0.55, 0.15, 0.75],
                    [0.25, 0.20, 0.80]],
                dtype=torch.float32,
                )
    positional_encode = PositionalEncoding(context_length = 6, embedding_dim = d_in)
    encoding = positional_encode.forward(input_embeddings)

    value = torch.arange(0, 6, 2, dtype = torch.long)
    print(value)


# @ Main Module Initialization 
if __name__ == "__main__":
    multihead_attention()