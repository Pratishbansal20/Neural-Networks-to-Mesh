import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
import pygmsh
import matplotlib.tri as mtri

# Import our custom modules
from NN1 import NN1Model
from NN2 import NN2Model
from run_pipeline import (
    points_inside_polygon, predict_N_inner, predict_stitched_scores, 
    select_constrained_indices, interpolate_final_vertices, build_grid_and_patches,
    get_padded_contour, subdivide_boundary, fit_scalers
)

def benchmark_pygmsh(contour, ls_val):
    start = time.perf_counter()
    with pygmsh.geo.Geometry() as geom:
        unique_poly = contour[:-1] if np.allclose(contour[0], contour[-1]) else contour
        geom.add_polygon(unique_poly, mesh_size=ls_val)
        mesh = geom.generate_mesh(verbose=False)
    pts = mesh.points[:, :2]
    end = time.perf_counter()
    return (end - start), len(pts)

def run_speed_evaluation():
    print("Pre-loading networks for benchmarking...")
    
    scalers = fit_scalers()
    (scaler_X1, scaler_y1), (scaler_X2, scaler_y2) = scalers
    
    nn1_model = NN1Model(input_size=23)
    nn1_model.load_state_dict(torch.load("nn1_model.pth"))
    nn1_model.eval()

    nn2_model = NN2Model(input_size=31, patch_size=4)
    nn2_model.load_state_dict(torch.load("nn2_model.pth"))
    nn2_model.eval()

    df = pd.read_csv("nn1_training_data.csv")
    row = df.iloc[50] # Pick a random 6 or 7-sided polygon shape from data
    
    padded_contour, contour_unpadded, _ = get_padded_contour(row)
    
    # Pre-build grid
    grid_pts, patch_indices_list = build_grid_and_patches()

    # The density values to test (Dense to Sub-Millimeter Sparse)
    ls_values = [0.2, 0.1, 0.08, 0.05, 0.03, 0.015, 0.01]
    
    times_pygmsh = []
    times_nn = []
    
    print("\n--- Starting Benchmark Suite ---")
    for ls_val in ls_values:
        print(f"Executing trial for ls = {ls_val}")
        
        # --- PYGMSH TIMING ---
        try:
            t_pg, n_pts = benchmark_pygmsh(contour_unpadded, ls_val)
        except Exception:
            t_pg = np.nan
        times_pygmsh.append(t_pg)
        
        # --- NN PIPELINE TIMING ---
        start_nn = time.perf_counter()
        
        N_I_pred = predict_N_inner(padded_contour, ls_val, nn1_model, scaler_X1, scaler_y1)
        stitched_scores = predict_stitched_scores(
            padded_contour, ls_val, nn2_model, scaler_X2, scaler_y2, grid_pts, patch_indices_list
        )
        inside_mask = points_inside_polygon(grid_pts, contour_unpadded)
        selected_indices = select_constrained_indices(stitched_scores, grid_pts, inside_mask, N_I_pred, ls_val)
        P_I_final = interpolate_final_vertices(
            selected_indices, grid_pts, patch_indices_list,
            nn2_model, scaler_X2, scaler_y2, padded_contour, ls_val,
            inside_mask=inside_mask
        )
        subdivided_contour = subdivide_boundary(contour_unpadded, ls_val)
        if P_I_final.shape[0] > 0:
            all_points = np.vstack([subdivided_contour[:-1], P_I_final])
        else:
            all_points = subdivided_contour[:-1]
            
        tri = mtri.Triangulation(all_points[:, 0], all_points[:, 1])
        
        end_nn = time.perf_counter()
        times_nn.append(end_nn - start_nn)
        
    # --- VISUALIZE TIMINGS ---
    print("\n--- PERFORMANCE SUMMARY ---")
    for ls, t_pg, t_nn in zip(ls_values, times_pygmsh, times_nn):
        speedup = t_pg / t_nn if t_nn > 0 else 0
        print(f"ls={ls:.2f} | PyGmsh: {t_pg*1000:.1f}ms | NN Pipeline: {t_nn*1000:.1f}ms | Speedup: {speedup:.1f}x")

    plt.figure(figsize=(9, 6))
    plt.plot(ls_values, [t*1000 for t in times_pygmsh], 'b-o', lw=2, label='Classical (PyGmsh)')
    plt.plot(ls_values, [t*1000 for t in times_nn], 'r-o', lw=2, label='AI Pipeline (NN1+NN2+Delaunay)')
    
    plt.title('Execution Speed vs Mesh Density (Lower is Better)')
    plt.xlabel('Target Mesh Element Size (ls) [Decreasing = Denser Mesh ->]')
    plt.ylabel('Execution Time (milliseconds)')
    plt.xlim(max(ls_values) + 0.05, min(ls_values) - 0.05) # Invert X axis so denser is right
    plt.yscale('log') # Log scale because traditional meshing blows up exponentially
    plt.grid(True, which="both", ls="--", alpha=0.5)
    plt.legend()
    plt.show()

if __name__ == "__main__":
    run_speed_evaluation()
