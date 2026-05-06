import pandas as pd
import numpy as np
import torch.nn as nn
import torch.optim as optim
import torch
import matplotlib.pyplot as plt
from matplotlib.path import Path
from sklearn.model_selection import train_test_split
from torch.utils.data import TensorDataset, DataLoader
from sklearn.preprocessing import MinMaxScaler
from scipy.spatial.distance import cdist

# --- 1. DATA LOADING AND PREPARATION (REVISED) ---

# Load CSV directly
df = pd.read_csv("nn2_patch_training_data.csv")

# Constants
MAX_PTS = 11
PATCH_SIZE = 4
N_CONTOUR = 2 * MAX_PTS

# 1.1 Define Feature and Target columns
feature_cols = df.columns[:N_CONTOUR].tolist() + ['ls']
for i in range(PATCH_SIZE):
    feature_cols += [f'gx{i}', f'gy{i}']
score_cols = [f'score{i}' for i in range(PATCH_SIZE)]

# 1.2 Get NumPy arrays
X_features = df[feature_cols].values.astype(np.float32)
y_targets = df[score_cols].values.astype(np.float32)

# *** 1.3 --- THE FIX: NORMALIZE FEATURES AND TARGETS --- ***
scaler_X = MinMaxScaler()
X_scaled = scaler_X.fit_transform(X_features)

scaler_y = MinMaxScaler()
y_scaled = scaler_y.fit_transform(y_targets)
# *** -------------------------------------------------- ***

# 1.4 Convert to torch tensors
X_tensor = torch.tensor(X_scaled, dtype=torch.float32)
y_tensor = torch.tensor(y_scaled, dtype=torch.float32)

# 1.5 Train/Test split
X_train, X_test, y_train, y_test = train_test_split(X_tensor, y_tensor, test_size=0.2, random_state=42)

# 1.6 DataLoaders
BATCH_SIZE = 128
train_ds = TensorDataset(X_train, y_train)
test_ds = TensorDataset(X_test, y_test)
train_loader = DataLoader(train_ds, batch_size=BATCH_SIZE, shuffle=True)
test_loader = DataLoader(test_ds, batch_size=BATCH_SIZE)

print(f"Data loaded AND SCALED: X_train shape {X_train.shape}, y_train shape {y_train.shape}")


# --- 2. MODEL DEFINITION ---

# Paper Specs for NN2:
# - Input: Contour PC, patch coordinates PGk, and ls.
# - Hidden Layers: "3 layers with batch normalization and ReLU for the first 2 layers"
# - Hidden Nodes: 2 * NC + NGk.
#   NC = 11 (Max edges/points).
#   NGk = 4 (Points in patch).
#   Hidden Nodes = 2 * 11 + 4 = 26.
# - Output: NGk (4 nodes, scores for the patch).
# - Dropout: Not explicitly mentioned in "3.1.3 NN i hyperparameters" for NN2, usually 0 or low.
#   However, "3.1.3" says "There are 3 layers with batch normalization and the ReLU activation function for the first 2 layers."
#   It doesn't explicitly mention dropout here, unlike NN1 diagram in Fig 4(a).
#   But good practice or previous code had it. I will remove dropout to strictly follow the text in 3.1.3.

MAX_PTS = 11
PATCH_POINTS = 4
HIDDEN_NODES = 2 * MAX_PTS + PATCH_POINTS # 26

class NN2Model(nn.Module):
    def __init__(self, input_size, patch_size):
        super().__init__()
        
        # Layer 1
        self.fc1 = nn.Linear(input_size, HIDDEN_NODES)
        self.bn1 = nn.BatchNorm1d(HIDDEN_NODES)
        
        # Layer 2
        self.fc2 = nn.Linear(HIDDEN_NODES, HIDDEN_NODES)
        self.bn2 = nn.BatchNorm1d(HIDDEN_NODES)
        
        # Layer 3 (Output Layer)
        self.fc3 = nn.Linear(HIDDEN_NODES, patch_size) 
        
        self.relu = nn.ReLU()
        # No Dropout mentioned in Sec 3.1.3 for NN2, so removing it to be exact.

    def forward(self, x):
        # Layer 1
        x = self.relu(self.bn1(self.fc1(x)))
        
        # Layer 2
        x = self.relu(self.bn2(self.fc2(x)))
        
        # Layer 3
        x = self.fc3(x)
        return x




# --- 4. VISUALIZATION HELPERS ---

# Helper function from generateNN2dataset.py
def build_grid_patch_indices(res=20):
    """Generates a list of indices for all 2x2 patches."""
    indices = []
    for i in range(res - 1):
        for j in range(res - 1):
            idx = i * res + j
            indices.append([idx, idx + 1, idx + res, idx + res + 1])
    return indices

# Helper function to check points in polygon
def points_inside_polygon(points, polygon):
    path = Path(polygon)
    return np.array([path.contains_point(p) for p in points])

# *** NEW CORE FUNCTION ***
def get_stitched_scores(model, df_row, n_grid=20, max_pts=11):
    """
    Correctly uses the patch-scorer model to generate a full
    score heatmap for a single contour.
    """
    model.eval()
    
    # 1. Reconstruct contour and features
    xs = [df_row[f'x{i}'] for i in range(max_pts)]
    ys = [df_row[f'y{i}'] for i in range(max_pts)]
    contour = np.array([[x, y] for x, y in zip(xs, ys) if x != 0 or y != 0])
    ls = df_row['ls']
    
    # Flattened contour + padding (22 elements)
    # Critical fix: Interleave xs and ys correctly so that flat array is [x0, y0, x1, y1...]
    contour_pairs = np.array([[x, y] for x, y in zip(xs, ys)])
    padded_contour = contour_pairs.flatten().astype(np.float32)
    # 2. Build grid and patch indices
    lin = np.linspace(-1.2, 1.2, n_grid)
    grid_pts = np.stack(np.meshgrid(lin, lin), axis=-1).reshape(-1, 2).astype(np.float32)
    patch_indices = build_grid_patch_indices(n_grid) # List of 361 patches
    
    # 3. Create arrays to "stitch" scores back together
    # We will average the scores for points in multiple patches
    total_scores = np.zeros(n_grid * n_grid, dtype=np.float32)
    score_counts = np.zeros(n_grid * n_grid, dtype=np.float32)
    
    # 4. Iterate over PATCHES, not points
    for patch_idx in patch_indices:
        # Get the (4, 2) coordinates for this patch
        patch_pts = grid_pts[patch_idx]
        
        # Build the 31-dim feature vector
        # [contour (22), ls (1), patch_coords (8)]
        feat = np.concatenate([
            padded_contour,
            [ls],
            patch_pts.flatten()
        ]).astype(np.float32)
        
        # FIX: Missing scaler transform!
        feat_scaled = scaler_X.transform(feat.reshape(1, -1))
        
        inp = torch.tensor(feat_scaled, dtype=torch.float32)
        
        # Get the 4 predicted scores
        with torch.no_grad():
            pred_scores_scaled = model(inp).cpu().numpy()

        # Invert scaling to get the "real" scores
        pred_scores = scaler_y.inverse_transform(pred_scores_scaled).flatten()
        
        # 5. Add scores and counts to the stitching arrays
        for i in range(4):
            point_index = patch_idx[i]
            total_scores[point_index] += pred_scores[i]
            score_counts[point_index] += 1
            
    # 6. Calculate average score
    # Avoid division by zero for any points not in a patch (e.g., last row/col)
    avg_scores = np.full(n_grid * n_grid, np.nan, dtype=np.float32)
    mask = score_counts > 0
    avg_scores[mask] = total_scores[mask] / score_counts[mask]
    
    # 7. Mask points outside the contour
    inside_mask = points_inside_polygon(grid_pts, contour)
    avg_scores[~inside_mask] = np.nan # Use NaN for easy plotting
    
    return grid_pts, avg_scores, contour, inside_mask

# --- Plot 1: Patch Score Bar Chart ---
def plot_patch_score_bar(model, X, y, test_indices=[0, 1, 2]):
    """Compares true vs. pred scores for a few test *patches*."""
    print("Plot 1: Comparing True vs. Predicted scores for sample patches...")
    model.eval()
    for idx in test_indices:
        with torch.no_grad():
            pred = model(X[idx].unsqueeze(0)).cpu().numpy().flatten()
        true = y[idx].cpu().numpy().flatten()
        
        plt.figure(figsize=(6, 3))
        ind = np.arange(PATCH_SIZE)
        width = 0.35
        plt.bar(ind - width/2, true, width, label='True Score', alpha=0.7)
        plt.bar(ind + width/2, pred, width, label='Predicted Score', alpha=0.7)
        plt.title(f'Patch score comparison (Test Set Patch Index {idx})')
        plt.xlabel('Point in Patch'); plt.ylabel('Score')
        plt.xticks(ind, ['p0', 'p1', 'p2', 'p3'])
        plt.legend()
        plt.tight_layout()
        plt.show()

# --- Plot 2: Full Score Heatmap ---
def plot_score_heatmap(model, df, sample_idx=0, n_grid=20):
    """Plots the full, stitched score heatmap for one contour."""
    print(f"Plot 2: Generating full score heatmap for sample contour {sample_idx}...")
    
    # Get the stitched scores
    grid_pts, scores, contour, _ = get_stitched_scores(
        model, df.iloc[sample_idx], n_grid
    )
    
    score_grid = scores.reshape(n_grid, n_grid)
    
    plt.figure(figsize=(7, 6))
    plt.imshow(score_grid, extent=(-1.2, 1.2, -1.2, 1.2), origin='lower', cmap='viridis_r')
    plt.plot(contour[:, 0], contour[:, 1], 'r-', lw=2, label='Contour')
    plt.title(f'Predicted Score Heatmap (Sample {sample_idx})\n(Lower score is better)')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(label="Predicted score (avg)")
    plt.legend()
    plt.show()

# --- Plot 3: Predicted Steiner Vertices ---
def plot_predicted_steiner(model, df_row, sample_idx=0, n_grid=20):
    """Selects the best spatially-distributed points."""
    print(f"Plot 3: Selecting constrained vertices for sample {sample_idx}...")
    
    # Get the stitched scores
    grid_pts, scores, contour, inside_mask = get_stitched_scores(
        model, df_row, n_grid
    )
    
    # Apply spatial constraint
    ls = df_row['ls']
    min_dist = ls * 0.7
    
    selected_indices = []
    available_scores = scores.copy()
    available_scores[~inside_mask] = np.inf
    
    # We don't have NN1 loaded here easily, so we just pick until the space is full
    # (i.e. no valid points left > min_dist away)
    while True:
        best_idx = np.argmin(available_scores)
        if available_scores[best_idx] == np.inf:
            break
        selected_indices.append(best_idx)
        available_scores[best_idx] = np.inf
        
        selected_pt = grid_pts[best_idx]
        distances = cdist(selected_pt.reshape(1, 2), grid_pts).flatten()
        available_scores[distances < min_dist] = np.inf 
        
    picks = grid_pts[selected_indices]
    
    valid_pts = grid_pts[inside_mask]
    valid_scores = scores[inside_mask]
    
    plt.figure(figsize=(7, 6))
    # Plot all valid grid points as a faint scatter
    scatter = plt.scatter(valid_pts[:, 0], valid_pts[:, 1], c=valid_scores, cmap='viridis_r', s=10, alpha=0.5)
    plt.plot(contour[:, 0], contour[:, 1], 'r-', lw=2, label='Contour')
    
    # Plot the selected points cleanly as black dots
    plt.scatter(picks[:, 0], picks[:, 1], color='black', s=40, marker='o', label=f'Selected Vertices ({len(picks)})')
    
    plt.title(f'Predicted Steiner Vertex Selection (NN2 - Sample {sample_idx})')
    plt.xlabel('x'); plt.ylabel('y')
    plt.colorbar(scatter, label="Predicted score (avg)")
    plt.legend()
    plt.show()


# --- 3. TRAINING AND EVALUATION FUNCTIONS ---

def train():
    model = NN2Model(input_size=X_train.shape[1], patch_size=y_train.shape[1])

    criterion = nn.MSELoss()
    # Paper Specs:
    # - Learning Rate = 10^-4
    # - Weight Decay = 10^-2
    # - Batch Size = 512
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-2)
    EPOCHS = 5000

    # --- 3. TRAINING LOOP ---

    print("Starting training...")
    try:
        import time
        start_time = time.time()
        for epoch in range(EPOCHS):
            model.train()
            train_loss = 0.0
            for xb, yb in train_loader:
                optimizer.zero_grad()
                preds = model(xb)
                loss = criterion(preds, yb)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * xb.size(0)
            train_loss /= len(train_ds)

            # Validation
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for xb, yb in test_loader:
                    preds = model(xb)
                    loss = criterion(preds, yb)
                    val_loss += loss.item() * xb.size(0)
            val_loss /= len(test_ds)

            elapsed = time.time() - start_time
            avg_time_per_epoch = elapsed / (epoch + 1)
            remaining_epochs = EPOCHS - (epoch + 1)
            eta_seconds = avg_time_per_epoch * remaining_epochs
            
            eta_str = time.strftime("%H:%M:%S", time.gmtime(eta_seconds))
            elapsed_str = time.strftime("%H:%M:%S", time.gmtime(elapsed))

            print(f"Epoch {epoch+1:4d}/{EPOCHS} | Train loss: {train_loss:.6f} | Val loss: {val_loss:.6f} | Elapsed: {elapsed_str} | ETA: {eta_str}")

    except KeyboardInterrupt:
        print("\nTraining interrupted. Saving current model...")
        
    torch.save(model.state_dict(), "nn2_model.pth")
    print("✅ NN2 model saved to nn2_model.pth")

def evaluate():
    try:
        model = NN2Model(input_size=X_train.shape[1], patch_size=y_train.shape[1])
        model.load_state_dict(torch.load("nn2_model.pth"))
        print("Loaded nn2_model.pth")
    except FileNotFoundError:
        print("Model file not found. Train first.")
        return

    # --- RUN VISUALIZATIONS ---

    # Get a few random, different contours to plot
    # (Test set patches might all be from the same contour)
    sample_indices = df.drop_duplicates(subset=feature_cols[:N_CONTOUR]).index
    if len(sample_indices) > 3:
        sample_indices = np.random.choice(sample_indices, 3, replace=False)
    else:
        sample_indices = sample_indices

    # Plot 1
    plot_patch_score_bar(model, X_test, y_test, test_indices=[0, 1, 2])

    # Plots 2 and 3 for a few different contours
    for idx in sample_indices:
        plot_score_heatmap(model, df, sample_idx=idx, n_grid=20)
        # Use NN1 to predict N, or just hardcode for now
        plot_predicted_steiner(model, df.iloc[idx], sample_idx=idx, n_grid=20)

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "--eval":
        evaluate()
    else:
        train()
