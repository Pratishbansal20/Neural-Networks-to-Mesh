import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import matplotlib.tri as mtri

# Import our custom modules
from NN1 import NN1Model
from NN2 import NN2Model
from run_pipeline import (
    points_inside_polygon, predict_N_inner, predict_stitched_scores, 
    select_constrained_indices, interpolate_final_vertices, build_grid_and_patches,
    subdivide_boundary, fit_scalers, get_padded_contour
)

def run_diverse_dataset_shapes_test():
    print("Loading AI Models and Dataset for Diverse Shape Testing...")
    
    # Load models
    scalers = fit_scalers()
    (scaler_X1, scaler_y1), (scaler_X2, scaler_y2) = scalers
    
    nn1_model = NN1Model(input_size=23)
    nn1_model.load_state_dict(torch.load("nn1_model.pth"))
    nn1_model.eval()

    nn2_model = NN2Model(input_size=31, patch_size=4)
    nn2_model.load_state_dict(torch.load("nn2_model.pth"))
    nn2_model.eval()

    # Load dataset to extract perfect, unclipped shapes
    df = pd.read_csv("nn2_patch_training_data.csv")
    feature_cols = df.columns[:22].tolist()
    unique_contours = df.drop_duplicates(subset=feature_cols)
    
    # Pick 5 distinctly different shapes from the dataset
    # By picking indices far apart, we get highly varied polygon structures
    test_indices = [0, 50, 100, 150, 200]
    selected_rows = unique_contours.iloc[test_indices]

    grid_pts, patch_indices_list = build_grid_and_patches()

    # Define 3 target edge lengths (Sparse, Medium, Dense)
    ls_values = [0.3, 0.2, 0.1]

    for i, row in selected_rows.reset_index(drop=True).iterrows():
        shape_name = f"Dataset Shape #{i+1}"
        for target_ls in ls_values:
            print(f"\n--- Generating: {shape_name} | ls = {target_ls} ---")
            
            # Use the clean, original points from the dataset WITHOUT any resampling
            padded_contour, contour_unpadded, _ = get_padded_contour(row)
            
            # Step 1: Predict required vertices (NN1)
            N_I_pred = predict_N_inner(padded_contour, target_ls, nn1_model, scaler_X1, scaler_y1)
            print(f"NN1 Predicted Target Vertices: {N_I_pred}")
            
            # Step 2: Generate spatial heatmap (NN2)
            stitched_scores = predict_stitched_scores(
                padded_contour, target_ls, nn2_model, scaler_X2, scaler_y2, grid_pts, patch_indices_list
            )
            
            # Step 3: Physically place grid points using geometric constraint
            inside_mask = points_inside_polygon(grid_pts, contour_unpadded)
            selected_indices = select_constrained_indices(stitched_scores, grid_pts, inside_mask, N_I_pred, target_ls)
            
            # Step 4: Fine-tune positions
            P_I_final = interpolate_final_vertices(
                selected_indices, grid_pts, patch_indices_list,
                nn2_model, scaler_X2, scaler_y2, padded_contour, target_ls,
                inside_mask=inside_mask
            )
            
            print(f"Final Vertices Placed: {len(P_I_final)}")
            
            # --- PLOTTING ---
            subdivided_contour = subdivide_boundary(contour_unpadded, target_ls)
            
            if P_I_final.shape[0] > 0:
                all_points = np.vstack([subdivided_contour[:-1], P_I_final])
            else:
                all_points = subdivided_contour[:-1]
                
            tri = mtri.Triangulation(all_points[:, 0], all_points[:, 1])
            
            # Filter external triangles for concave shapes
            if P_I_final.shape[0] > 0:
                tri_centers = np.mean(all_points[tri.triangles], axis=1)
                mask = ~points_inside_polygon(tri_centers, contour_unpadded)
                tri.set_mask(mask)
            
            plt.figure(figsize=(6, 6))
            plt.triplot(tri, 'go-', lw=1.0, alpha=0.7)
            plt.plot(contour_unpadded[:, 0], contour_unpadded[:, 1], 'k-', lw=3, label='Boundary')
            plt.title(f"{shape_name}\nTarget ls={target_ls} | Final Vertices={len(P_I_final)}")
            plt.gca().set_aspect('equal')
            plt.axis('off') # Clean plot
            plt.tight_layout()
            plt.show()

if __name__ == "__main__":
    run_diverse_dataset_shapes_test()
