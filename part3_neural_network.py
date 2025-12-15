import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score

# Load the training and testing datasets
train_df = pd.read_csv("KDDTrain.csv")
test_df = pd.read_csv("KDDTest.csv")

# Separate features and binary target label (normal vs attack)
X_train = train_df.drop(columns=["label", "attack_type"])
y_train = train_df["label"]         

X_test = test_df.drop(columns=["label", "attack_type"])
y_test = test_df["label"]

# Convert features and labels to PyTorch tensors
X_train_tensor = torch.tensor(X_train.values, dtype=torch.float32)
y_train_tensor = torch.tensor(y_train.values, dtype=torch.float32).view(-1, 1) 

X_test_tensor = torch.tensor(X_test.values, dtype=torch.float32)
y_test_tensor = torch.tensor(y_test.values, dtype=torch.float32).view(-1, 1)

# Create dataset and dataloader for batch training
train_dataset = TensorDataset(X_train_tensor, y_train_tensor)
train_loader = DataLoader(train_dataset, batch_size=256, shuffle=True)

# Get input dimension from the number of features
input_dim = X_train.shape[1]

# Define a simple feed-forward neural network for binary classification
class IDSNet(nn.Module):
    def __init__(self):
        super(IDSNet, self).__init__()
        self.fc1 = nn.Linear(input_dim, 64)     # First hidden layer
        self.fc2 = nn.Linear(64, 32)            # Second hidden layer
        self.out = nn.Linear(32, 1)             # Output layer (single value)

    def forward(self, x):
        x = torch.relu(self.fc1(x))             # ReLU activation after first layer
        x = torch.relu(self.fc2(x))             # ReLU activation after second layer
        x = torch.sigmoid(self.out(x))          # Sigmoid for binary probability output
        return x

# Instantiate the model
model = IDSNet()

# Binary Cross Entropy loss (suitable for binary classification)
criterion = nn.BCELoss()              
# Adam optimizer with learning rate 0.001
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)  

num_epochs = 10
print("\n===Training epochs===")
# Training loop
for epoch in range(num_epochs):
    model.train()   
    epoch_loss = 0.0   

    for batch_X, batch_y in train_loader: 
        optimizer.zero_grad()               # Clear gradients
        outputs = model(batch_X)            # Forward pass
        loss = criterion(outputs, batch_y)  # Compute loss
        loss.backward()                     # Backward pass
        optimizer.step()                    # Update weights

        epoch_loss += loss.item()           # Accumulate loss

    avg_loss = epoch_loss / len(train_loader)   
    print(f"Epoch {epoch+1}/{num_epochs}, Loss: {avg_loss:.4f}")

# Switch to evaluation mode (disables dropout, etc.)
model.eval()    
with torch.no_grad():   
    test_outputs = model(X_test_tensor)     # Get predictions on test set
    y_pred_probs = test_outputs.numpy().flatten()   # Convert to numpy and flatten
    y_pred = (y_pred_probs >= 0.5).astype(int)      # Threshold at 0.5 for binary prediction

# Print evaluation metrics on the test set
print("\n=== Neural Network (PyTorch) Evaluation ===")
print("Accuracy :", accuracy_score(y_test, y_pred))
print("Precision:", precision_score(y_test, y_pred))
print("Recall   :", recall_score(y_test, y_pred))
print("F1-score :", f1_score(y_test, y_pred))