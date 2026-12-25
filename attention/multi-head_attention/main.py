# Implementation of multi-Head Attention Using matrices Split approach 
from pathlib import Path
import pandas as pd 
import torch 
from data.dataset import Dataset
from models.model import ModelLayer
from training.trainer import Trainer
from visualization.attention_visual import AttentionVisualizer
from visualization.training_visual import TrainingVisualizer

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

    # 3. Define device using for model 
    device = torch.device('cpu')

    # 4. call model layer & create model object to get logits 
    model = ModelLayer(
        vocab_size = vocab_size, 
        context_length = context_length, 
        embedding_dim = d_in,
        d_out = d_out, 
        num_heads = num_heads, 
        dropout = 0.01
    ).to(device)

    attention_visualize = AttentionVisualizer()
    training_visualize = TrainingVisualizer()

    # 5. Output Visualization Before Training 
    model.eval()

    with torch.no_grad():
        initial_output = model(tokens)

        # @ Get attention_weights, context_vecs & logits 
        input_embeddings = initial_output['input_embeddings']
        initial_attention_weights = initial_output['attention_weight']
        initial_context_vectors = initial_output['context_vectors']
        initial_logits = initial_output['logits']


    attention_visualize.plot_attention_matrix(
        attention_matrix = initial_attention_weights
    )

    # 6. Model Tranining 
    trainer = Trainer(
            model = model, 
            learning_rate = 0.001
        )
    
    loss_history = trainer.train(input_ids = tokens, epochs = 500)

    # @ Start model evaluation 
    model.eval()

    with torch.no_grad():

        # @ Call model to start training
        output = model(tokens)

        # @ Get attention_weights, context_vecs & logits 
        attention_weights = output['attention_weight']
        context_vectors = output['context_vectors']
        logits = output['logits']


    attention_visualize.plot_attention_matrix(
        attention_matrix = attention_weights
    )
    
    training_visualize.plot_loss(
            training_loss = loss_history
        )
    
    print('Training Completed Successfully')
        

# @ Main Module Initialization 
if __name__ == "__main__":
    multihead_attention()