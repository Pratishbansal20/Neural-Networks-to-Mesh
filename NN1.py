import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from torch.utils.data import TensorDataset, DataLoader

# --- 1. LOAD AND PREPROCESS THE DATABASE ---

# 1.1 Load
df = pd.read_csv("nn1_training_data.csv")

# 1.2 Split features (X) vs label (y)
# X = All contour coordinates (x0, y0, ...) and the 'ls' value
# y = The target: 'num_inner_vertices'
X = df.drop(columns=["num_inner_vertices"]).values
y = df["num_inner_vertices"].to_numpy().reshape(-1, 1) # Reshape for scaler

# 1.3 Normalize
# Normalize features (X) to [0, 1]
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X)

# Normalize target (y) to [0, 1].
# This makes the regression task easier for the NN.
scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y)

# 1.4 Train/Test split
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y_scaled, test_size=0.2, random_state=42
)

# 1.5 Convert all data to PyTorch Tensors
X_train = torch.tensor(X_train, dtype=torch.float32)
y_train = torch.tensor(y_train, dtype=torch.float32)
X_test  = torch.tensor(X_test,  dtype=torch.float32)
y_test  = torch.tensor(y_test,  dtype=torch.float32)

print(f"Data prepared: {len(X_train)} train samples, {len(X_test)} test samples.")


# --- 2. DEFINE AND INSTANTIATE THE MODEL ---

# Paper Specs for NN1:
# - Input: Contour PC and ls
# - Hidden Layers: "3 layers with batch normalization and ReLU for the first 2 layers"
# - Hidden Nodes: 4 * NC (Number of edges).
#   Since we use a fixed input size padding to MAX_PTS=11, we will use NC=11.
#   Hidden Nodes = 4 * 11 = 44.
# - Output: NI (1 node)

MAX_PTS = 11 # From GenerateNN1dataset.py
HIDDEN_NODES = 16 * MAX_PTS # Increased from 4*NC to 16*NC to solve underfitting

class NN1Model(nn.Module):
    def __init__(self, input_size):
        super(NN1Model, self).__init__()
        # Layer 1
        self.fc1 = nn.Linear(input_size, HIDDEN_NODES)
        self.bn1 = nn.BatchNorm1d(HIDDEN_NODES)
        
        # Layer 2
        self.fc2 = nn.Linear(HIDDEN_NODES, HIDDEN_NODES)
        self.bn2 = nn.BatchNorm1d(HIDDEN_NODES)
        
        # Layer 3 (Output Layer)
        self.fc3 = nn.Linear(HIDDEN_NODES, 1)
        
        # Activation
        self.relu = nn.ReLU()

    def forward(self, x):
        # Layer 1: FC -> BN -> ReLU
        x = self.relu(self.bn1(self.fc1(x)))
        
        # Layer 2: FC -> BN -> ReLU
        x = self.relu(self.bn2(self.fc2(x)))
        
        # Layer 3: FC (Output)
        x = self.fc3(x)
        return x



# --- 3. TRAINING AND EVALUATION FUNCTIONS ---

def train():
    # Instantiate model, loss, and optimizer
    model = NN1Model(input_size=X_train.shape[1])
    criterion = nn.MSELoss() # Mean Squared Error (L2 norm minimized)

    # Paper Specs: 
    # - Learning Rate = 10^-4
    # - Weight Decay = 10^-1
    # - Batch Size = 512
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-1)

    # 3.1) Wrap tensors in Dataset + DataLoader for mini-batch training
    train_ds = TensorDataset(X_train, y_train)
    test_ds  = TensorDataset(X_test,  y_test)

    BATCH_SIZE = 512
    train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
    test_loader  = DataLoader(test_ds,  batch_size=BATCH_SIZE) # No shuffle needed for test

    # 3.2) Training loop
    # Paper Specs: 3000 Epochs
    epochs = 3000
    train_losses, test_losses = [], []
    print("Starting training...")

    try:
        import time
        start_time = time.time()
        for epoch in range(1, epochs + 1):
            # --- Training pass ---
            model.train() 
            running_train_loss = 0.0
            
            for xb, yb in train_loader:
                optimizer.zero_grad()      # Clear old gradients
                preds = model(xb)          # Forward pass
                loss  = criterion(preds, yb) # Calculate loss
                loss.backward()            # Backpropagate
                optimizer.step()           # Update weights
                
                # Track loss
                running_train_loss += loss.item() * xb.size(0)
            
            # Calculate average train loss for the epoch
            avg_train_loss = running_train_loss / len(train_ds)
            train_losses.append(avg_train_loss)
            
            # --- Validation pass ---
            model.eval() 
            running_test_loss = 0.0
            with torch.no_grad(): # Disable gradient calculation
                for xb, yb in test_loader:
                    preds = model(xb)
                    running_test_loss += criterion(preds, yb).item() * xb.size(0)
            
            avg_test_loss = running_test_loss / len(test_ds)
            test_losses.append(avg_test_loss)
            
            elapsed = time.time() - start_time
            avg_time_per_epoch = elapsed / epoch
            remaining_epochs = epochs - epoch
            eta_seconds = avg_time_per_epoch * remaining_epochs
            
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
            
            print(f"Epoch {epoch:4d}/{epochs} | Train Loss: {avg_train_loss:.6f} | Test Loss: {avg_test_loss:.6f} | Elapsed: {elapsed_str} | ETA: {eta_str}")

    except KeyboardInterrupt:
        print("\nTraining interrupted by user. Saving current model...")
        
    # 3.3) Plot loss curves
    plt.figure(figsize=(10, 5))
    plt.plot(train_losses, label="Train Loss")
    plt.plot(test_losses,  label="Test Loss")
    plt.xlabel("Epoch"); plt.ylabel("MSE Loss")
    plt.title("NN1 Training and Validation Loss")
    plt.legend(); plt.show()

    # --- 5. SAVE THE MODEL ---
    torch.save(model.state_dict(), "nn1_model.pth")
    print(f"✅ NN1 model saved to nn1_model.pth")


def evaluate():
    try:
        model = NN1Model(input_size=X_train.shape[1])
        model.load_state_dict(torch.load("nn1_model.pth"))
        print("Loaded nn1_model.pth")
    except FileNotFoundError:
        print("Model file not found. Train first.")
        return

    model.eval()
    with torch.no_grad():
        # Get predictions on the test set
        y_pred_scaled = model(X_test).numpy()

    # Invert scaling to get "real" vertex counts
    y_pred = scaler_y.inverse_transform(y_pred_scaled)
    y_true = scaler_y.inverse_transform(y_test.numpy())

    # Optional: Round predictions to nearest integer
    y_pred_rounded = np.round(y_pred)

    # Metrics
    mae = np.mean(np.abs(y_pred - y_true))
    print(f"Mean Absolute Error: {mae:.2f}")

    # Scatter plot: predicted vs. actual
    plt.figure(figsize=(8, 8))
    plt.scatter(y_true, y_pred, alpha=0.5)
    # Add a "perfect fit" (y=x) line in red
    plt.plot([y_true.min(), y_true.max()],[y_true.min(), y_true.max()], 'r--', label="Perfect Fit (y=x)")
    plt.xlabel("Actual Number of Vertices")
    plt.ylabel("Predicted Number of Vertices")
    plt.title(f"NN1: Predicted vs. True (Test Set)\nMAE: {mae:.2f}")
    plt.legend()
    plt.grid(True, linestyle='--', alpha=0.6)
    plt.show()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        evaluate()
    else:
        train()
