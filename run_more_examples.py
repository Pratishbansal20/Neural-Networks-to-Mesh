import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
import random
import time

# Import pipeline helper functions
from run_pipeline import fit_scalers, build_grid_and_patches, run_and_plot_sample
from NN1 import NN1Model
from NN2 import NN2Model
# NN3 import
try:
    from NN3 import NN3Model
except ImportError:
    NN3Model = None

def main():
    print("--- Running Additional Pipeline Examples ---")
    
    # 1. Load Data and Scalers
    print("Loading scalers...")
    (scaler_X1, scaler_y1), (scaler_X2, scaler_y2) = fit_scalers()

    # 2. Load Models
    print("Loading models...")
    
    nn1_model = NN1Model(input_size=23)
    try:
        nn1_model.load_state_dict(torch.load("nn1_model.pth"))
        print("Loaded NN1")
    except Exception as e:
        print(f"Failed to load NN1: {e}")
        return

    nn1_model.eval()

    # Load NN2
    nn2_model = NN2Model(input_size=31, patch_size=4)
    try:
        nn2_model.load_state_dict(torch.load("nn2_model.pth"))
        print("Loaded NN2")
    except Exception as e:
        print(f"Failed to load NN2: {e}")
        return
    nn2_model.eval()
    
    # Load NN3
    nn3_model = None
    if NN3Model:
        nn3_model = NN3Model()
        try:
            nn3_model.load_state_dict(torch.load("nn3_model.pth"))
            nn3_model.eval()
            print("Loaded NN3")
        except:
            print("NN3 checkpoint not found or mismatch. Skipping NN3.")
            nn3_model = None

    models = (nn1_model, nn2_model, nn3_model)
    scalers = ((scaler_X1, scaler_y1), (scaler_X2, scaler_y2))
    grid_data = build_grid_and_patches()

    # 3. Select Random Contours
    df_nn2 = pd.read_csv("nn2_patch_training_data.csv")
    # Get unique contours by coordinates
    unique_contours = df_nn2.drop_duplicates(subset=['x0', 'x1', 'x2'])
    
    total_contours = len(unique_contours)
    print(f"Total unique contours available: {total_contours}")
    
    # Pick 5 random indices
    random.seed(time.time())
    indices = random.sample(range(total_contours), 5)
    
    # 4. Run loop
    for i, idx in enumerate(indices):
        row = unique_contours.iloc[idx]
        
        # Vary ls slightly
        ls = random.choice([0.15, 0.2, 0.3, 0.4])
        
        sample_id = f"Rand-{i+1}"
        print(f"\nGeneratng Sample {sample_id} (Index {idx}) | ls={ls}")
        
        try:
            run_and_plot_sample(
                sample_row=row,
                override_ls=ls,
                sample_id=sample_id,
                models=models,
                scalers=scalers,
                grid_data=grid_data
            )
            # Short pause
            time.sleep(1)
        except Exception as e:
            print(f"Error processing sample {sample_id}: {e}")
            import traceback
            traceback.print_exc()

if __name__ == "__main__":
    main()
