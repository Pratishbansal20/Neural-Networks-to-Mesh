import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd
import numpy as np
from torch.utils.data import TensorDataset, DataLoader
from sklearn.model_selection import train_test_split

# --- Constants ---
MAX_SIDES = 10
MAX_POINTS = MAX_SIDES + 1 # 11
MAX_INNER = 10
NUM_FILTERS = MAX_POINTS # NC filters as per paper? Paper says "NC number of filters"
FILTER_SIZE = 2
STRIDE = 1 # Paper says stride 2, but for small input (11x2), stride 2 reduces dim too fast. 
           # Checking paper: "Convolution is done using a stride of 2 and filter size 2x2."
           # Input PC is "ordered in a circular way".
           # We'll stick to paper as best as possible.

# Flattened sizes
INPUT_CONTOUR_DIM = 2 * MAX_POINTS
INPUT_INNER_DIM = 2 * MAX_INNER
OUTPUT_DIM = MAX_POINTS * (MAX_POINTS + MAX_INNER)

class NN3Model(nn.Module):
    def __init__(self):
        super(NN3Model, self).__init__()
        
        # 1. 2D Convolution on Contour Coordinates
        # Paper: "2-D convolution... stride 2, filter 2x2... max pooling stride 2 filter 2x1"
        # Input to Conv2d: (Batch, 1, NC, 2) -> We treat (x,y) as width=2? 
        # Or (Batch, 1, 2, NC)? 
        # Paper says "coordinates PC that are ordered in a circular way".
        
        # Let's assume input is (Batch, 1, NC, 2).
        # Conv2d(in=1, out=NC, kernel=(2, 2), stride=2)
        # For NC=11:
        # H_out = floor((11 - 2)/2 + 1) = 5
        # W_out = floor((2 - 2)/2 + 1) = 1
        # Output: (Batch, NC, 5, 1)
        
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=MAX_POINTS, kernel_size=(2, 2), stride=2)
        
        # Max Pooling
        # Paper: "Max pooling is then applied with stride 2 with 2 x 1 filters"
        # Input: (Batch, NC, 5, 1)
        # Pool Kernel: (2, 1)
        # H_out = floor((5 - 2)/2 + 1) = 2
        # W_out = 1
        # Output: (Batch, NC, 2, 1)
        
        self.pool1 = nn.MaxPool2d(kernel_size=(2, 1), stride=(2, 1))
        
        # Flattened Conv Output Size
        # NC * 2 * 1 = 11 * 2 = 22
        self.conv_flat_size = MAX_POINTS * 2 
        
        # Concatenate with Inner Vertices (2 * NI = 20)
        self.mlp_input_size = self.conv_flat_size + INPUT_INNER_DIM
        
        # MLP Layers
        # Paper: "3 fully connected layers with batch normalization and tanh... for first 2 layers"
        # "Number of hidden nodes... is 2 * NC * (NC + NI)"
        # NC=11, NI=10. Hidden = 2 * 11 * 21 = 462.
        
        hidden_nodes = 2 * MAX_POINTS * (MAX_POINTS + MAX_INNER)
        
        self.fc1 = nn.Linear(self.mlp_input_size, hidden_nodes)
        self.bn1 = nn.BatchNorm1d(hidden_nodes)
        
        self.fc2 = nn.Linear(hidden_nodes, hidden_nodes)
        self.bn2 = nn.BatchNorm1d(hidden_nodes)
        
        self.fc3 = nn.Linear(hidden_nodes, OUTPUT_DIM)
        
        self.tanh = nn.Tanh()
        
    def forward(self, contour, inner):
        # contour: (Batch, 2*NC) -> Reshape to (Batch, 1, NC, 2)
        batch_size = contour.shape[0]
        print(f"DEBUG NN3: Input contour shape: {contour.shape}")
        x = contour.view(batch_size, 1, MAX_POINTS, 2)
        print(f"DEBUG NN3: Reshaped x: {x.shape}")
        
        x = self.conv1(x)
        print(f"DEBUG NN3: After Conv1: {x.shape}")
        x = self.pool1(x)
        print(f"DEBUG NN3: After Pool1: {x.shape}")
        
        x = x.view(batch_size, -1) # Flatten
        print(f"DEBUG NN3: Flattened x: {x.shape}")
        
        # Concatenate with Inner Points
        combined = torch.cat([x, inner], dim=1)
        print(f"DEBUG NN3: Combined: {combined.shape}")
        
        x = self.tanh(self.bn1(self.fc1(combined)))
        x = self.tanh(self.bn2(self.fc2(x)))
        x = self.fc3(x)
        
        return x


# --- TRAIN AND EVALUATE ---

def train():
    # Load Data
    try:
        df = pd.read_csv("nn3_training_data.csv")
    except:
        print("Data not found. Run GenerateNN3dataset.py first.")
        return

    # Prepare Tensors
    cx_cols = [c for c in df.columns if c.startswith('cx') or c.startswith('cy')]
    ix_cols = [c for c in df.columns if c.startswith('ix') or c.startswith('iy')]
    a_cols = [c for c in df.columns if c.startswith('a')]
    
    X_cont = torch.tensor(df[cx_cols].values, dtype=torch.float32)
    X_inn = torch.tensor(df[ix_cols].values, dtype=torch.float32)
    Y = torch.tensor(df[a_cols].values, dtype=torch.float32)
    
    dataset = TensorDataset(X_cont, X_inn, Y)
    loader = DataLoader(dataset, batch_size=512, shuffle=True)
    
    model = NN3Model()
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-1)
    
    print("Starting NN3 Training...")
    EPOCHS = 3000 
    
    try:
        import time
        start_time = time.time()
        for epoch in range(1, EPOCHS+1):
            model.train()
            epoch_loss = 0
            for xc, xi, y in loader:
                optimizer.zero_grad()
                pred = model(xc, xi)
                loss = criterion(pred, y)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                
            avg_loss = epoch_loss / len(loader)
            elapsed = time.time() - start_time
            avg_time_per_epoch = elapsed / epoch
            remaining_epochs = EPOCHS - epoch
            eta_seconds = avg_time_per_epoch * remaining_epochs
            
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))
                
            print(f"Epoch {epoch:4d}/{EPOCHS} | Loss: {avg_loss:.6f} | Elapsed: {elapsed_str} | ETA: {eta_str}")

    except KeyboardInterrupt:
        print("Training interrupted. Saving model...")
            
    torch.save(model.state_dict(), "nn3_model.pth")
    print("✅ NN3 Model Saved.")

def evaluate():
    try:
        import pandas as pd
        df = pd.read_csv("nn3_training_data.csv")
    except:
        print("Data not found. Run GenerateNN3dataset.py first.")
        return

    model = NN3Model()
    try:
        model.load_state_dict(torch.load("nn3_model.pth"))
        model.eval()
        print("Loaded nn3_model.pth")
    except FileNotFoundError:
        print("Model file not found. Train the model first.")
        return

    # Prepare Tensors
    cx_cols = [c for c in df.columns if c.startswith('cx') or c.startswith('cy')]
    ix_cols = [c for c in df.columns if c.startswith('ix') or c.startswith('iy')]
    a_cols = [c for c in df.columns if c.startswith('a')]
    
    X_cont = torch.tensor(df[cx_cols].values, dtype=torch.float32)
    X_inn = torch.tensor(df[ix_cols].values, dtype=torch.float32)
    Y = torch.tensor(df[a_cols].values, dtype=torch.float32)
    
    # Calculate overall MSE
    criterion = nn.MSELoss()
    with torch.no_grad():
        preds = model(X_cont, X_inn)
        loss = criterion(preds, Y).item()
    print(f"Overall Evaluation MSE Loss: {loss:.6f}")
    
    # Binarize predictions for accuracy metric
    preds_bin = (preds > 0.5).float()
    acc = (preds_bin == Y).float().mean().item()
    print(f"Binary Matrix Accuracy (Threshold 0.5): {acc*100:.2f}%")

    # Visualize a few samples
    import matplotlib.pyplot as plt
    import numpy as np
    
    num_samples_to_plot = 3
    indices = np.random.choice(len(df), num_samples_to_plot, replace=False)
    
    fig, axes = plt.subplots(num_samples_to_plot, 2, figsize=(10, 4 * num_samples_to_plot))
    if num_samples_to_plot == 1:
        axes = [axes]
        
    for i, idx in enumerate(indices):
        gt = Y[idx].numpy().reshape(11, 21)
        pred = preds[idx].numpy().reshape(11, 21)
        
        ax1 = axes[i, 0] if num_samples_to_plot > 1 else axes[0]
        ax2 = axes[i, 1] if num_samples_to_plot > 1 else axes[1]
        
        im1 = ax1.imshow(gt, cmap='viridis', vmin=0, vmax=1)
        ax1.set_title(f"Sample {idx} - Ground Truth")
        fig.colorbar(im1, ax=ax1, fraction=0.046, pad=0.04)
        
        im2 = ax2.imshow(pred, cmap='viridis', vmin=0, vmax=1)
        ax2.set_title(f"Sample {idx} - Predicted")
        fig.colorbar(im2, ax=ax2, fraction=0.046, pad=0.04)
        
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        evaluate()
    else:
        train()
