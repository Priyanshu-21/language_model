# Embedding Visualization: Prepare, compare and plot Embeddings 
import matplotlib.pyplot as plt 
import torch 

class EmbeddingVisualization():
    def __init__(self):
        pass 

    # @ Prepare matrix into numpy values matrix
    def prepare_vectors(self, tensor: torch.Tensor):

        # Remove batch dimension from the matrix (batch, n, n) --> (n, n)
        vectors = tensor.detach().cpu().squeeze(0)

        if (vectors.shape[-1] != 3):
            raise TypeError('vectors are not in 3D Shape, use dim reduction method')

        return vectors.numpy()

    def plot_embeddings(self, vectors, title):

        # Convert vectors tensor to numpy to plot values 
        vectors = self.prepare_vectors(vectors)

        fig = plt.figure(figsize = (10, 7))
        ax = fig.add_subplot(111, projection = '3d')

        # plot Individual token vectors 
        ax.scatter(
            vectors[:, 0], # Column 0
            vectors[:, 1], # Column 1
            vectors[:, 2], # Column 2
            s = 70
        )

        # Add label for each dimension 
        for i, point in enumerate(vectors):
            ax.text(
                point[0],
                point[1],
                point[2],
                f"Token {i}"
            )

        ax.set_title(title)
        ax.set_xlabel('Dim 1')
        ax.set_ylabel('Dim 2')
        ax.set_zlabel('Dim 3')

        plt.tight_layout()
        plt.show()

    def compare_embeddings(self, input_embedding, context_vector):
        # Convert vectors into numerical values 
        original = self.prepare_vectors(input_embedding)
        context = self.prepare_vectors(context_vector)

        fig = plt.figure(figsize = (14, 6))
        ax1 = fig.add_subplot(221, projection = '3d')
        ax2 = fig.add_subplot(222, projection = '3d')

        ax1.scatter(
            original[:, 0], 
            original[:, 1],
            original[:, 2], 
            s = 70
        )

        ax2.scatter(
                    context[:, 0], 
                    context[:, 1],
                    context[:, 2], 
                    s = 70
                )
        for i in range(len(original)):
            ax1.text(*original[i], str(i))

        for i in range(len(context)):
            ax2.text(*context[i], str(i))

        ax1.set_title('Before Attention')
        ax2.set_title('After Attention')

        for ax in [ax1, ax2]:
            ax.set_xlabel('Dim 1')
            ax.set_ylabel('Dim 2')
            ax.set_zlabel('Dim 3')

        plt.tight_layout()
        plt.show()