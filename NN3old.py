import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader, random_split
import matplotlib.pyplot as plt
import random

# --- 1. Constants ---
HIDDEN_SIZE = 128
ENCODER_LSTM_LAYERS = 1
DECODER_LSTM_LAYERS = 1
BATCH_SIZE = 8 # Keep batch size small for this complex model
LEARNING_RATE = 1e-4
EPOCHS = 50

# Input/Output shapes from our data
MAX_VERTICES = 500
MAX_EDGES = 1500
MAX_DECODER_STEPS = MAX_EDGES * 2 # 3000 (i_1, j_1, i_2, j_2, ...)
VERTEX_DIM = 2 # (x, y)

# --- 2. Custom Dataset Loader ---
class MeshDataset(Dataset):
    """Loads the npz file for the Pointer Network."""
    def __init__(self, npz_file):
        print(f"Loading data from {npz_file}...")
        data = np.load(npz_file)
        
        # X_vertices: (N, 500, 2) -> Input to Encoder
        self.X_vertices = torch.tensor(data['X_vertices'], dtype=torch.float32)
        
        # Y_edges: (N, 1500, 2) -> Target for Decoder
        # We must flatten it and use int64 for the loss function
        self.Y_edges_flat = torch.tensor(data['Y_edges'], dtype=torch.int64).flatten(start_dim=1)
        # Y_edges_flat shape is (N, 3000)
        
        print("Data loaded.")
        print(f"X_vertices shape: {self.X_vertices.shape}")
        print(f"Y_edges_flat shape: {self.Y_edges_flat.shape}")

    def __len__(self):
        return len(self.X_vertices)

    def __getitem__(self, idx):
        # Return the input vertices and the flattened target sequence of indices
        return self.X_vertices[idx], self.Y_edges_flat[idx]

# --- 3. Pointer Network Model ---

class PointerAttention(nn.Module):
    """The 'pointer' mechanism."""
    def __init__(self, hidden_size):
        super().__init__()
        self.W1 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.W2 = nn.Linear(hidden_size, hidden_size, bias=False)
        self.V = nn.Linear(hidden_size, 1, bias=False)

    def forward(self, decoder_output, encoder_outputs):
        # decoder_output: (B, 1, H)
        # encoder_outputs: (B, N_v, H)
        
        # W1_enc: (B, N_v, H)
        W1_enc = self.W1(encoder_outputs)
        # W2_dec: (B, 1, H)
        W2_dec = self.W2(decoder_output)
        
        # Add decoder state to all encoder outputs (uses broadcasting)
        # tanh_sum: (B, N_v, H)
        tanh_sum = torch.tanh(W1_enc + W2_dec)
        
        # scores: (B, N_v, 1)
        scores = self.V(tanh_sum)
        # scores: (B, N_v)
        scores = scores.squeeze(2)
        
        return scores

class NN3_PtrNet(nn.Module):
    def __init__(self, hidden_size, vertex_dim=2, max_verts=MAX_VERTICES):
        super().__init__()
        self.hidden_size = hidden_size
        
        # --- Encoder ---
        # Reads the (x, y) coordinates of all vertices
        self.encoder_lstm = nn.LSTM(
            input_size=vertex_dim,
            hidden_size=hidden_size,
            num_layers=ENCODER_LSTM_LAYERS,
            batch_first=True
        )
        
        # --- Decoder ---
        # Input to the decoder at each step is the (x,y) coord of the
        # vertex it *just* pointed to (for teacher forcing)
        self.decoder_lstm = nn.LSTM(
            input_size=vertex_dim,
            hidden_size=hidden_size,
            num_layers=DECODER_LSTM_LAYERS,
            batch_first=True
        )
        
        # --- Pointer ---
        self.attention = PointerAttention(hidden_size)
        
        # A learnable "Go" token (a fake coordinate) to start the decoder
        self.decoder_go_token = nn.Parameter(torch.randn(1, 1, vertex_dim))

    def forward(self, X_vertices, Y_target_indices, teacher_forcing_ratio=0.5):
        # X_vertices: (B, 500, 2)
        # Y_target_indices: (B, 3000)
        
        B, N_v, _ = X_vertices.shape # B=BatchSize, N_v=500
        N_steps = Y_target_indices.shape[1] # N_steps=3000
        
        # --- 1. Encoder Pass ---
        # enc_outputs: (B, 500, H) - All hidden states
        # enc_hidden: (1, B, H) - The final hidden state
        enc_outputs, enc_hidden = self.encoder_lstm(X_vertices)
        
        # Initialize decoder state with encoder's final state
        dec_hidden = enc_hidden
        
        # First decoder input is the <GO> token
        dec_input = self.decoder_go_token.repeat(B, 1, 1) # (B, 1, 2)
        
        # Store all decoder "pointer" distributions
        outputs = []
        
        # --- 2. Decoder Pass (with Teacher Forcing) ---
        for t in range(N_steps):
            # dec_output: (B, 1, H)
            dec_output, dec_hidden = self.decoder_lstm(dec_input, dec_hidden)
            
            # scores: (B, 500)
            scores = self.attention(dec_output, enc_outputs)
            
            # We use LogSoftmax for NLLLoss
            # log_probs: (B, 500)
            log_probs = F.log_softmax(scores, dim=1)
            outputs.append(log_probs)
            
            # --- Teacher Forcing ---
            use_teacher_force = random.random() < teacher_forcing_ratio
            
            # Get the true target index for this step
            true_target_idx = Y_target_indices[:, t] # (B,)
            
            if use_teacher_force:
                # Use the *true* vertex as the next input

                # --- START FIX ---

                # 1. Create the mask for -1 (stop) tokens FIRST
                # mask shape: (B, 1, 1)
                mask = (true_target_idx == -1).view(B, 1, 1)

                # 2. Clamp the indices to prevent the crash
                # Replace all -1s with 0s (a valid, safe index)
                cloned_idx = true_target_idx.clone()
                cloned_idx[true_target_idx == -1] = 0 # Now all indices are >= 0
                
                # 3. Expand the "safe" indices for gathering
                # idx_expanded shape: (B, 1, 2)
                idx_expanded = cloned_idx.view(B, 1, 1).expand(B, 1, 2)

                # 4. Gather the (x,y) coordinates. This is now safe.
                dec_input = torch.gather(X_vertices, 1, idx_expanded)
                
                # 5. Use the ORIGINAL mask to zero-out the inputs
                #    that corresponded to a -1 token.
                #    This feeds a (0,0) vector for <STOP> tokens.
                dec_input = dec_input.masked_fill(mask, 0.0)
                
                # --- END FIX ---
            else:
                # Use the model's *own* prediction as the next input
                pred_idx = log_probs.argmax(dim=1) # (B,)
                idx_expanded = pred_idx.view(B, 1, 1).expand(B, 1, 2)
                dec_input = torch.gather(X_vertices, 1, idx_expanded)
        
        # (B, 3000, 500)
        return torch.stack(outputs, dim=1)

# --- 4. Training Script ---

def main():
    # Set up device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    
    # Load data
    dataset = MeshDataset('nn3_pointer_data.npz')
    
    # Split
    train_size = int(0.85 * len(dataset))
    test_size = len(dataset) - train_size
    train_dataset, test_dataset = random_split(dataset, [train_size, test_size])
    
    train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    print(f"Loaded {len(dataset)} samples. {train_size} train, {test_size} test.")
    
    # Init model
    model = NN3_PtrNet(HIDDEN_SIZE).to(device)
    optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # Loss Function: NLLLoss
    # We MUST ignore the -1 padding tokens
    criterion = nn.NLLLoss(ignore_index=-1) 

    
    print("Starting training...")
    for epoch in range(1, EPOCHS + 1):
        model.train()
        total_train_loss = 0

        print(f"\n--- Starting Epoch {epoch}/{EPOCHS} ---")
        
        for i, (xb_verts, yb_indices) in enumerate(train_loader):
            xb_verts = xb_verts.to(device)
            yb_indices = yb_indices.to(device) # (B, 3000)
            
            optimizer.zero_grad()
            
            # log_probs: (B, 3000, 500)
            log_probs = model(xb_verts, yb_indices, teacher_forcing_ratio=0.5)
            
            # --- CRITICAL: Reshape for NLLLoss ---
            # NLLLoss expects (N, C) and (N)
            # We flatten the first two dimensions
            
            # (B * 3000, 500)
            log_probs_flat = log_probs.view(-1, MAX_VERTICES)
            # (B * 3000)
            yb_indices_flat = yb_indices.view(-1)
            
            loss = criterion(log_probs_flat, yb_indices_flat)
            
            loss.backward()
            optimizer.step()
            
            total_train_loss += loss.item()

            print(f"  Epoch {epoch} | Batch {i+1}/{len(train_loader)} processed | Batch Loss: {loss.item():.4f}")
        
        avg_train_loss = total_train_loss / len(train_loader)
        
        # --- Validation ---
        model.eval()
        total_val_loss = 0
        with torch.no_grad():
            for xb_verts, yb_indices in test_loader:
                xb_verts = xb_verts.to(device)
                yb_indices = yb_indices.to(device)
                
                # No teacher forcing for validation
                log_probs = model(xb_verts, yb_indices, teacher_forcing_ratio=0.0)
                
                log_probs_flat = log_probs.view(-1, MAX_VERTICES)
                yb_indices_flat = yb_indices.view(-1)
                
                loss = criterion(log_probs_flat, yb_indices_flat)
                total_val_loss += loss.item()
        
        avg_val_loss = total_val_loss / len(test_loader)
        
        print(f"Epoch {epoch:2d}/{EPOCHS} | Train Loss: {avg_train_loss:.4f} | Val Loss: {avg_val_loss:.4f}")

    # Save the final model
    torch.save(model.state_dict(), "nn3_pointer_model.pth")
    print("✅ NN3 model saved to nn3_pointer_model.pth")
    
    # --- 5. Visualization ---
    print("Plotting one sample from the test set...")
    model.eval()
    with torch.no_grad():
        # Get one sample
        xb_verts, yb_indices = next(iter(test_loader))
        xb_sample = xb_verts[0].unsqueeze(0).to(device) # (1, 500, 2)
        yb_sample = yb_indices[0].to(device)           # (3000,)
        
        # Get model prediction
        log_probs = model(xb_sample, yb_sample.unsqueeze(0), teacher_forcing_ratio=0.0)
        
        # Get the predicted indices
        pred_indices = log_probs.argmax(dim=2).squeeze(0) # (3000,)
        
        # Move to CPU for plotting
        xb_sample_cpu = xb_sample.squeeze(0).cpu().numpy()
        pred_indices_cpu = pred_indices.cpu().numpy()
        
        # --- Plotting ---
        plt.figure(figsize=(10, 5))
        
        # Get valid vertices (those not padded with 0,0)
        valid_mask = (xb_sample_cpu[:, 0] != 0) | (xb_sample_cpu[:, 1] != 0)
        valid_points = xb_sample_cpu[valid_mask]
        
        # Plot 1: Ground Truth
        ax1 = plt.subplot(1, 2, 1)
        ax1.scatter(valid_points[:, 0], valid_points[:, 1], s=10)
        true_edges = yb_sample.cpu().numpy().reshape(MAX_EDGES, 2)
        for i, j in true_edges:
            if i == -1 or j == -1: break # Stop at padding
            p1 = xb_sample_cpu[i]
            p2 = xb_sample_cpu[j]
            ax1.plot([p1[0], p2[0]], [p1[1], p2[1]], 'g-', lw=0.5)
        ax1.set_title("Ground Truth Mesh")
        
        # Plot 2: Predicted Mesh
        ax2 = plt.subplot(1, 2, 2)
        ax2.scatter(valid_points[:, 0], valid_points[:, 1], s=10)
        pred_edges = pred_indices_cpu.reshape(MAX_EDGES, 2)
        for i, j in pred_edges:
            if i == -1 or j == -1: break # Stop at padding
            if i >= len(valid_points) or j >= len(valid_points): continue # Safety check
            p1 = xb_sample_cpu[i]
            p2 = xb_sample_cpu[j]
            ax2.plot([p1[0], p2[0]], [p1[1], p2[1]], 'b-', lw=0.5)
        ax2.set_title("Predicted Mesh (NN3)")
        
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    main()