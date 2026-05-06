import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.preprocessing import MinMaxScaler
import matplotlib.pyplot as plt
from matplotlib.path import Path
from scipy.spatial.distance import cdist
import time

# --- 1. IMPORT MODEL DEFINITIONS ---
from NN1 import NN1Model
from NN2 import NN2Model

# --- 2. GLOBAL CONSTANTS ---
MAX_PTS = 11
PATCH_SIZE = 4
N_CONTOUR = 2 * MAX_PTS
GRID_RES = 40
BOX_MIN, BOX_MAX = -1.2, 1.2

# --- 3. HELPER FUNCTIONS ---

def build_grid_and_patches():
    lin = np.linspace(BOX_MIN, BOX_MAX, GRID_RES)
    grid_pts = np.stack(np.meshgrid(lin, lin), axis=-1).reshape(-1, 2).astype(np.float32)
    patch_indices = []
    for i in range(GRID_RES - 1):
        for j in range(GRID_RES - 1):
            idx = i * GRID_RES + j
            patch_indices.append([idx, idx + 1, idx + GRID_RES, idx + GRID_RES + 1])
    return grid_pts, np.array(patch_indices)

def points_inside_polygon(points, polygon):
    path = Path(polygon)
    return path.contains_points(points)

def get_padded_contour(df_row):
    xs = [df_row[f'x{i}'] for i in range(MAX_PTS)]
    ys = [df_row[f'y{i}'] for i in range(MAX_PTS)]
    
    # Critical fix: Interleave xs and ys correctly so that flat array is [x0, y0, x1, y1...]
    contour_pairs = np.array([[x, y] for x, y in zip(xs, ys)])
    padded_contour_flat = contour_pairs.flatten().astype(np.float32)
    
    contour_unpadded = np.array([[x, y] for x, y in zip(xs, ys) if x != 0 or y != 0])
    if not np.allclose(contour_unpadded[0], contour_unpadded[-1]):
        contour_unpadded = np.vstack([contour_unpadded, contour_unpadded[0]])
    ls_original = df_row['ls']
    return padded_contour_flat, contour_unpadded, ls_original

def fit_scalers():
    print("Fitting scalers...")
    # NN1 Scalers
    df1 = pd.read_csv("nn1_training_data.csv")
    X1 = df1.drop(columns=["num_inner_vertices"]).to_numpy().astype(np.float32)
    y1 = df1["num_inner_vertices"].to_numpy().astype(np.float32).reshape(-1, 1)
    scaler_X1 = MinMaxScaler().fit(X1)
    scaler_y1 = MinMaxScaler().fit(y1)
    
    # NN2 Scalers
    df2 = pd.read_csv("nn2_patch_training_data.csv")
    feature_cols = df2.columns[:N_CONTOUR].tolist() + ['ls']
    for i in range(PATCH_SIZE): feature_cols += [f'gx{i}', f'gy{i}']
    score_cols = [f'score{i}' for i in range(PATCH_SIZE)]
    X2 = df2[feature_cols].values.astype(np.float32)
    y2 = df2[score_cols].values.astype(np.float32)
    scaler_X2 = MinMaxScaler().fit(X2)
    scaler_y2 = MinMaxScaler().fit(y2)
    
    print("Scalers fitted.")
    return (scaler_X1, scaler_y1), (scaler_X2, scaler_y2)

# --- 4. PIPELINE FUNCTIONS ---

def predict_N_inner(padded_contour, ls, model, scaler_X, scaler_y):
    model.eval()
    nn1_input_flat = np.append(padded_contour, ls)
    nn1_input_scaled = scaler_X.transform(nn1_input_flat.reshape(1, -1))
    inp = torch.tensor(nn1_input_scaled, dtype=torch.float32)
    with torch.no_grad():
        pred_scaled = model(inp)
    pred_unscaled = scaler_y.inverse_transform(pred_scaled.numpy())
    N_I = int(np.round(pred_unscaled[0, 0]))
    return max(0, N_I)

def predict_stitched_scores(padded_contour, ls, model, scaler_X, scaler_y, grid_pts, patch_indices):
    model.eval()
    total_scores = np.zeros(GRID_RES * GRID_RES, dtype=np.float32)
    score_counts = np.zeros(GRID_RES * GRID_RES, dtype=np.float32)
    base_feat = np.append(padded_contour, ls)
    
    for i, patch_idx in enumerate(patch_indices):
        patch_pts = grid_pts[patch_idx]
        feat_flat = np.concatenate([base_feat, patch_pts.flatten()])
        feat_scaled = scaler_X.transform(feat_flat.reshape(1, -1))
        inp = torch.tensor(feat_scaled, dtype=torch.float32)
        
        with torch.no_grad():
            pred_scores_scaled = model(inp).cpu().numpy()
        pred_scores = scaler_y.inverse_transform(pred_scores_scaled).flatten()
        
        for k in range(4):
            point_index = patch_idx[k]
            total_scores[point_index] += pred_scores[k]
            score_counts[point_index] += 1
            
    avg_scores = np.full(GRID_RES * GRID_RES, np.inf, dtype=np.float32)
    mask = score_counts > 0
    avg_scores[mask] = total_scores[mask] / score_counts[mask]
    return avg_scores

def select_constrained_indices(scores, grid_pts, inside_mask, N_I, ls):
    selected_indices = []
    available_scores = scores.copy()
    available_scores[~inside_mask] = np.inf
    
    # Relax constraint to allow smoother filling
    min_dist = ls * 0.7 
    
    # We use NN1's predicted N_I as a structural guideline, but allow the geometric 
    # constraint to naturally dictate the stopping point if NN1 heavily underpredicts an unseen shape.
    generous_upper_bound = max(N_I * 3, 800)
    
    for _ in range(generous_upper_bound):
        best_idx = np.argmin(available_scores)
        # If all valid space is mathematically packed, we stop naturally!
        if available_scores[best_idx] == np.inf:
            break
        selected_indices.append(best_idx)
        available_scores[best_idx] = np.inf
        selected_pt = grid_pts[best_idx]
        
        # Eliminate neighborhood
        distances = cdist(selected_pt.reshape(1, 2), grid_pts).flatten()
        available_scores[distances < min_dist] = np.inf 
        
    return selected_indices

def interpolate_final_vertices(selected_indices, grid_pts, patch_indices, model, scaler_X, scaler_y, padded_contour, ls, inside_mask):
    # This is the FIXED version from our last conversation
    final_vertices = []
    bottom_left_to_patch = {patch[0]: patch for patch in patch_indices}
    
    for idx in selected_indices:
        if idx not in bottom_left_to_patch:
            final_vertices.append(grid_pts[idx])
            continue
            
        patch_idx = bottom_left_to_patch[idx]
        patch_pts = grid_pts[patch_idx]
        
        base_feat = np.append(padded_contour, ls)
        feat_flat = np.concatenate([base_feat, patch_pts.flatten()])
        feat_scaled = scaler_X.transform(feat_flat.reshape(1, -1))
        inp = torch.tensor(feat_scaled, dtype=torch.float32)
        
        with torch.no_grad():
            scores_scaled = model(inp).cpu().numpy()
        scores = scaler_y.inverse_transform(scores_scaled).flatten()
        
        scores[scores < 1e-6] = 1e-6
        weights = 1.0 / scores
        
        # FIX: Zero-out weights for points outside the contour
        patch_inside_mask = inside_mask[patch_idx]
        weights[~patch_inside_mask] = 0.0
        
        weighted_coords = patch_pts * weights[:, np.newaxis]
        
        if np.sum(weights) < 1e-9:
            final_vertices.append(grid_pts[idx])
        else:
            P_I = np.sum(weighted_coords, axis=0) / np.sum(weights)
            final_vertices.append(P_I)
            
    return np.array(final_vertices)

# --- 5. NEW CLEAN PLOTTING FUNCTION ---

def subdivide_boundary(contour, ls):
    boundary_pts = []
    for i in range(len(contour) - 1):
        p1 = contour[i]
        p2 = contour[i+1]
        dist = np.linalg.norm(p2 - p1)
        num_segments = max(1, int(np.round(dist / ls)))
        for j in range(num_segments):
            pt = p1 + (p2 - p1) * (j / num_segments)
            boundary_pts.append(pt)
    boundary_pts.append(contour[-1])
    return np.array(boundary_pts)

def plot_final_result(contour, final_vertices, ls, N_I_pred, N_I_actual, sample_id=""):
    """
    Generates a clean, presentation-ready plot showing the fully
    triangulated mesh using Delaunay fallback when NN3 is skipped.
    """
    import matplotlib.tri as mtri
    
    plt.figure(figsize=(8, 8))
    
    # Subdivide the boundary so outer triangles are appropriately sized
    subdivided_contour = subdivide_boundary(contour, ls)
    
    # Combine contour and final internal vertices
    if final_vertices.shape[0] > 0:
        all_points = np.vstack([subdivided_contour[:-1], final_vertices])
    else:
        all_points = subdivided_contour[:-1]
        
    # Perform Delaunay triangulation
    tri = mtri.Triangulation(all_points[:, 0], all_points[:, 1])
    
    # Optional: Filter out triangles whose centers are outside the polygon
    # (Matplotlib Delaunay triangulates the convex hull, so we mask external triangles)
    if final_vertices.shape[0] > 0:
        tri_centers = np.mean(all_points[tri.triangles], axis=1)
        mask = ~points_inside_polygon(tri_centers, contour)
        tri.set_mask(mask)
    
    # Plot the mesh (edges)
    plt.triplot(tri, 'go-', lw=1.0, alpha=0.6)
    
    # Plot the contour
    plt.plot(contour[:, 0], contour[:, 1], 'k-', lw=2, label='Boundary')
    
    title = (f"Final Mesh (Sample {sample_id}) - Delaunay Fallback\n"
             f"ls={ls:.2f} | N_I={N_I_actual}")
    plt.title(title)
    plt.gca().set_aspect('equal')
    plt.legend()
    plt.show()

# --- 6. NEW MAIN EXECUTION LOOP ---

def run_and_plot_sample(sample_row, override_ls, sample_id, models, scalers, grid_data):
    """
    Runs the full pipeline for a single sample and plots the
    clean, final result.
    """
    print(f"\n--- Processing Sample {sample_id} with ls = {override_ls:.2f} ---")
    
    # Unpack models, scalers, and grid data
    if len(models) == 3:
        nn1_model, nn2_model, nn3_model = models
    else:
        nn1_model, nn2_model = models
        nn3_model = None

    (scaler_X1, scaler_y1), (scaler_X2, scaler_y2) = scalers
    grid_pts, patch_indices_list = grid_data
    
    # Use the specified ls
    ls_to_use = override_ls
    
    # Get contour info
    padded_contour, contour_unpadded, _ = get_padded_contour(sample_row)
    
    # Step 1: Predict N_I
    N_I_pred = predict_N_inner(padded_contour, ls_to_use, nn1_model, scaler_X1, scaler_y1)
    print(f"Step 1: NN1 Predicted N_I = {N_I_pred}")
    
    # Step 2: Get Score Heatmap
    stitched_scores = predict_stitched_scores(
        padded_contour, ls_to_use, nn2_model, scaler_X2, scaler_y2, grid_pts, patch_indices_list
    )
    print("Step 2: NN2 Heatmap Generated.")
    
    # Create inside/outside mask
    inside_mask = points_inside_polygon(grid_pts, contour_unpadded)
    
    # Step 3: Constrained Selection
    selected_indices = select_constrained_indices(
        stitched_scores, grid_pts, inside_mask, N_I_pred, ls_to_use
    )
    N_I_actual = len(selected_indices)
    print(f"Step 3: Selected {N_I_actual} constrained grid points.")
    
    # Step 4: Interpolation
    P_I_final = interpolate_final_vertices(
        selected_indices, grid_pts, patch_indices_list,
        nn2_model, scaler_X2, scaler_y2, padded_contour, ls_to_use,
        inside_mask=inside_mask
    )
    print("Step 4: Interpolation complete.")
    
    # Step 4: Interpolation
    P_I_final = interpolate_final_vertices(
        selected_indices, grid_pts, patch_indices_list,
        nn2_model, scaler_X2, scaler_y2, padded_contour, ls_to_use,
        inside_mask=inside_mask
    )
    print("Step 4: Interpolation complete.")
    
    # Step 5: NN3 & Triangulation
    if len(models) > 2 and models[2] is not None:
        try:
            nn3_model = models[2]
            
            # P_I_final is (N_I, 2). Needs padding to MAX_INNER=10
            # Contour needs padding to MAX_POINTS=11
            
            # Prepare Inputs for NN3
            # 1. Contour (already padded in padded_contour, but need to check size)
            
            MAX_POINTS_NN3 = 11
            MAX_INNER_NN3 = 10
            
            # If we have more vertices than NN3 can handle, fallback to Delaunay to show the true distribution
            if len(P_I_final) > MAX_INNER_NN3:
                print(f"Warning: NN3 only supports up to {MAX_INNER_NN3} inner vertices, but {len(P_I_final)} were generated.")
                print("Falling back to full Delaunay triangulation to show complete vertex distribution!")
                plot_final_result(contour_unpadded, P_I_final, ls_to_use, N_I_pred, N_I_actual, sample_id)
                return
            
            P_I_final_nn3 = P_I_final

            # Reconstruct contour from padded flat
            # `padded_contour` from Step 1 has size 22.
            # Convert P_I_final to flat list
            inn_flat = P_I_final_nn3.flatten().tolist()
            pad_i = [0.0] * (2 * MAX_INNER_NN3 - len(inn_flat))
            
            # `padded_contour` from Step 1 has size 22 (2*11).
            # Convert to list
            if isinstance(padded_contour, np.ndarray):
                c_flat = padded_contour.tolist()
            else:
                c_flat = padded_contour
                
            # Input Tensor
            c_tensor = torch.tensor([c_flat], dtype=torch.float32)
            i_tensor = torch.tensor([inn_flat + pad_i], dtype=torch.float32)
            
            with torch.no_grad():
                # connection_table_flat: (1, 231) -> 11 * 21
                pred_table = nn3_model(c_tensor, i_tensor)
                
            # Reshape to (NC, NC+NI) -> (11, 21)
            conn_matrix = pred_table.view(MAX_POINTS_NN3, MAX_POINTS_NN3 + MAX_INNER_NN3).numpy()
            
            print("Step 5: NN3 Connection Table Predicted.")
            
            # Step 6: Triangulation
            from Triangulation import triangulate
            
            # Use the capped vertices for triangulation input if we want consistency with NN3,
            # BUT the physical mesh should probably use all points?
            # However, NN3 only predicted connections for the first 10.
            # So we must use P_I_final_nn3 for triangulation to match the matrix.
            
            triangles = triangulate(contour_unpadded, P_I_final_nn3, conn_matrix)
            print(f"Step 6: Triangulation complete. {len(triangles)} elements.")
            
            # Step 7: Plotting
            plt.figure(figsize=(8, 8))
            
            # Plot Mesh (Triangulation)
            plt.triplot(np.vstack([contour_unpadded[:-1], P_I_final_nn3])[:, 0], 
                        np.vstack([contour_unpadded[:-1], P_I_final_nn3])[:, 1], 
                        triangles, 'go-', lw=1.0, alpha=0.6)
            
            # Plot Contour strictly
            plt.plot(contour_unpadded[:, 0], contour_unpadded[:, 1], 'k-', lw=2, label='Boundary')
            
            # Plot Vertices (Subtle)
            # plt.scatter(P_I_final_nn3[:, 0], P_I_final_nn3[:, 1], color='black', s=10)
            
            title = (f"Final Mesh (Sample {sample_id})\n"
                     f"ls={ls_to_use} | N_I={len(P_I_final_nn3)}")
            plt.title(title)
            plt.gca().set_aspect('equal')
            plt.legend()
            plt.show()
            
            return # Skip the old plot
            
        except Exception as e:
            print(f"Error in NN3/Triangulation step: {e}")
            # Fallback to old plot
    
    # Step 5: Plot final result (Old way if NN3 fails)
    plot_final_result(contour_unpadded, P_I_final, ls_to_use, N_I_pred, N_I_actual, sample_id)

if __name__ == "__main__":
    
    # --- 1. Load all models and data ONCE ---
    print("Loading models and fitting scalers...")
    (scaler_X1, scaler_y1), (scaler_X2, scaler_y2) = fit_scalers()

    nn1_model = NN1Model(input_size=23)
    nn1_model.load_state_dict(torch.load("nn1_model.pth"))
    
    nn2_model = NN2Model(input_size=31, patch_size=4)
    nn2_model.load_state_dict(torch.load("nn2_model.pth"))
    
    grid_pts, patch_indices_list = build_grid_and_patches()
    
    # Load all unique contours from the dataset
    df_nn2 = pd.read_csv("nn2_patch_training_data.csv")
    unique_contours = df_nn2.drop_duplicates(subset=['x0', 'x1', 'x2'])
    print(f"Found {len(unique_contours)} unique contours to test.")
    
    # Load NN3 Model
    print("Loading NN3 model...")
    try:
        from NN3 import NN3Model
        nn3_model = NN3Model()
        nn3_model.load_state_dict(torch.load("nn3_model.pth"))
        nn3_model.eval()
    except Exception as e:
        print(f"NN3 Model not found or error loading: {e}. Pipeline will skip NN3 step.")
        nn3_model = None

    # Package for convenience
    models = (nn1_model, nn2_model, nn3_model)
    scalers = ((scaler_X1, scaler_y1), (scaler_X2, scaler_y2))
    grid_data = (grid_pts, patch_indices_list)
    
    # --- 2. Run Pipeline on desired samples ---
    
    # --- Test Case 1: Same Contour, Different Densities ---
    print("\n--- Test Case 1: Same Contour, Different Densities ---")
    contour_1_row = unique_contours.iloc[10] # Pick a sample contour
    ls_values_to_test = [0.4, 0.2, 0.1]
    
    for i, ls in enumerate(ls_values_to_test):
        run_and_plot_sample(
            sample_row=contour_1_row,
            override_ls=ls,
            sample_id=f"1-{i+1}",
            models=models,
            scalers=scalers,
            grid_data=grid_data
        )
        time.sleep(1) # Pause to let plots display

    # --- Test Case 2: Different Contour ---
    print("\n--- Test Case 2: A Different Contour Shape ---")
    contour_2_row = unique_contours.iloc[25] # Pick a different sample
    
    run_and_plot_sample(
        sample_row=contour_2_row,
        override_ls=0.15, # A medium-dense mesh
        sample_id="2-1",
        models=models,
        scalers=scalers,
        grid_data=grid_data
    )

    print("\n--- All tests complete. ---")