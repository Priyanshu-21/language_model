# Visualization method to visualize attention blocks (score & matrix)
import matplotlib.pyplot as plt
import torch

class AttentionVisualizer:
    def plot_attention_matrix(self, attention_matrix, token_labels= None):
        # Remove batch dimesion from the attention matrix & convert into numpy numbers 
        attention_matrix = attention_matrix.detach().cpu().squeeze(0).numpy()

        context_length = attention_matrix.shape[0]

        if token_labels is None:
            token_labels = [
                            f'T{i}' for i in range (context_length)
                        ]
            
        # Plat attention matrix into heat-map visualization 
        fig, ax = plt.subplots(figsize = (10, 8))
        image = ax.imshow(
            attention_matrix, 
            cmap =  'viridis', 
            interpolation = 'nearest'
        )

        ax.set_title('Attention Weights Matrix')
        ax.set_xlabel('Keys')
        ax.set_ylabel('Queries')

        ax.set_xticks(range(context_length))
        ax.set_yticks(range(context_length))

        ax.set_xticklabels(token_labels, rotation = 45)
        ax.set_yticklabels(token_labels)

        # @ Create Heat-map 
        fig.colorbar(image, ax = ax, label = 'Attention Weights')

        plt.tight_layout()
        plt.show()

