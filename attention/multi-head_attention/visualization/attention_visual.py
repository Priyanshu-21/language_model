# Visualization method to visualize attention blocks (score & matrix)
import matplotlib.pyplot as plt
import torch

class AttentionVisualizer:
    def plot_attention_matrix(self, attention_matrix, token_labels= None):
        attention_matrix = attention_matrix.detach().cpu()

        if attention_matrix.ndim == 4:
            if attention_matrix.shape[0] != 1:
                raise ValueError('Visualization supports one batch at a time')
            attention_matrix = attention_matrix.squeeze(0)
        elif attention_matrix.ndim == 2:
            attention_matrix = attention_matrix.unsqueeze(0)

        if attention_matrix.ndim != 3:
            raise ValueError('Attention matrix must have shape (heads, queries, keys)')

        attention_matrix = attention_matrix.numpy()
        num_heads, context_length, _ = attention_matrix.shape

        if token_labels is None:
            token_labels = [
                            f'T{i}' for i in range (context_length)
                        ]
            
        num_columns = min(num_heads, 2)
        num_rows = (num_heads + num_columns - 1) // num_columns
        fig, axes = plt.subplots(
            num_rows,
            num_columns,
            figsize=(max(10, 5 * num_columns), max(8, 4 * num_rows)),
            squeeze=False,
            constrained_layout=True,
        )

        for head_index, ax in enumerate(axes.flat):
            if head_index >= num_heads:
                fig.delaxes(ax)
                continue

            image = ax.imshow(
                attention_matrix[head_index],
                cmap='viridis',
                interpolation='nearest',
            )
            ax.set_title(f'Head {head_index + 1}')
            ax.set_xlabel('Keys')
            ax.set_ylabel('Queries')
            ax.set_xticks(range(context_length))
            ax.set_yticks(range(context_length))
            ax.set_xticklabels(token_labels, rotation=45)
            ax.set_yticklabels(token_labels)

        fig.suptitle('Attention Weights Matrix')
        fig.colorbar(image, ax=axes.ravel().tolist(), label='Attention Weights')

        plt.show()

