# Main file to run for self_attention block 
from data.dataset import Dataset
from models.model_layer import ModelLayer
from visualization.embedding_visual import EmbeddingVisualization
from visualization.attention_visual import AttentionVisualizer
from visualization.training_visual import TrainingVisualizer
from trainings.trainer import TrainingModel
import torch

def self_attention():
    # 1. Get token_id extracted from the dataset & convert into tensors (vectors)
    tokens = Dataset.convert_sentence()
    input_ids = torch.tensor(tokens, dtype = torch.long).unsqueeze(0)

    # 2. Set configuration parameters 
    vocab_size = 50257
    embedding_dim = 3 # No. of features in embedding vectors 
    context_length = 512

    # 3. Set Device settings 
    '''
    Pytoch is not compatible with Nvidia GetForce360x (Need to check on this)
    device = torch.device(
        'cuda' if torch.cuda.is_available() else 'cpu'
    )
    '''
    device = torch.device("cpu")


    input_ids = input_ids.to(device)

    # 4. Model = Input Embeddings + Casual Attention Block + Output Layer
    model = ModelLayer(
        vocab_size, 
        embedding_dim, 
        context_length
    ).to(device)

    print(f'Self Attention Model: {model}')

    # 5. Initialize the visualizer classes 
    embedding_visual = EmbeddingVisualization()
    attention_visual = AttentionVisualizer()
    training_visual = TrainingVisualizer()

    # Before Training: Visualization 
    model.eval()

    with torch.no_grad():

        initial_outputs = model(input_ids)

        initial_embeddings = initial_outputs['input_embeddings']
        initial_attention = initial_outputs['attention_matrix']
        initial_context = initial_outputs['context_vectors']


    # @ Plot these Graphs (Before Training)
    embedding_visual.plot_embeddings(
        initial_embeddings, 
        'Token Embedding before Training'
        )

    attention_visual.plot_attention_matrix(initial_attention)

    embedding_visual.plot_embeddings(
                initial_context, 
                'Context Vectors before Training'
                )

    # Training: Model Traning 
    trainer = TrainingModel(
        model = model, 
        learning_rate = 0.001
    )

    loss_history = trainer.train(
        input_ids = input_ids, 
        epochs = 500
    )

    # Model Evaluations: After Training + Visualization 
    model.eval()

    with torch.no_grad():

        final_outputs = model(input_ids)
        
        final_embeddings = final_outputs['input_embeddings']
        final_attention = final_outputs['attention_matrix']
        final_context = final_outputs['context_vectors']

    # @ Compare Input Embeddings with Context Vectors 
    embedding_visual.compare_embeddings(
        final_embeddings, 
        final_context
    )   

    # @ Get Heat-Map of Final Attention matrix
    attention_visual.plot_attention_matrix(final_attention)

    # @ Compare Cross-Entropy Loss for each epoch (Iterations)
    training_visual.plot_loss(loss_history)

    # Training Processes Completed 
    print("Training Completed Successfully")
        


if __name__ == "__main__":
    self_attention()