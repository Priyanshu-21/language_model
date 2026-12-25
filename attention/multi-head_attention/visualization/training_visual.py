# Loss visualization of each epoch in graph visualization
import matplotlib.pyplot as plt

class TrainingVisualizer: 
    def plot_loss(self, training_loss):

        plt.figure(figsize = (10, 5))

        plt.plot(
            range(1, len(training_loss) + 1), 
            training_loss, 
            label = 'Training Loss'
        )

        plt.title('Training Loss Visualization')
        plt.xlabel('Epoch')
        plt.ylabel('Cross Entropy Loss')

        plt.legend()
        plt.grid(True)

        plt.tight_layout()
        plt.show()