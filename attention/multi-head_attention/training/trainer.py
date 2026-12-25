# Training Attention model using Cross-Entropy loss function and Adam Optimizer 
import torch 
import torch.nn as nn 
import torch.optim as optim

class Trainer(nn.Module):
    def __init__(self, model, learning_rate: float = 0.001):
        super().__init__()

        self.model = model 

        # @ Define and Initialize model training & loss calculation parameters 
        self.optimizer = optim.Adam(
            model.parameters(), 
            lr = learning_rate
        )

        # @ Define loss function: Cross-Entropy Loss for next token prediction 
        self.loss_function = nn.CrossEntropyLoss()

        # @ loss_history: list to record each logits (output) loss 
        self.loss_history = []
        
    def train(self, input_ids, epochs = 500):
        self.model.train()

        # Train: Input-Sequence except the last value
        x = input_ids[:, :-1]

        # Predicted: Input-Sequence except the firt token
        y = input_ids[:, 1:]

        # @ Training loop 
        for epoch in range(epochs): 

            # @ Rest the gradients to zero
            self.optimizer.zero_grad()

            # Forward Propagation 
            output = self.model(x)

            logits = output["logits"]

            # Calculate loss projection
            loss = self.loss_function(
                logits.reshape(-1, logits.size(-1)), 
                y.reshape(-1) # Convert matrix into row-wise matrix
            ) 

            # @ Model training Using Backprograpation (minimizing loss)
            loss.backward()

            # @ Update parameters: TokenEmbedding, (Query, Key, Value) Layer & Output Layer
            self.optimizer.step()

            # @ Record loss history 
            self.loss_history.append(
                loss.item()
            )

            # @ Epoch information: in every 25 iterations 
            if (epoch + 1) % 25 == 0:
                print(
                    f'Epoch: { (epoch + 1) / epochs}'
                    f'loss: {loss.item():.6f}'
                )
        
        return self.loss_history



        
