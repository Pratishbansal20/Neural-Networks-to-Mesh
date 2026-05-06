import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from scipy.spatial.distance import cdist
import matplotlib.tri as mtri
import pygmsh
from matplotlib.path import Path

# Import our custom modules
from NN1 import NN1Model
from NN2 import NN2Model
from run_pipeline import (
    points_inside_polygon, predict_N_inner, predict_stitched_scores, 
    select_constrained_indices, interpolate_final_vertices, build_grid_and_patches,
    get_padded_contour, subdivide_boundary, fit_scalers
)

# 1. Triangle Quality Math
def calculate_triangle_quality(pts, tri_indices):
    """
    Calculates the quality of triangles based on the ratio of inscribed to circumscribed circles.
    Formula: beta = 2 * (R_in / R_out) = (b+c-a)*(c+a-b)*(a+b-c) / (a*b*c)
    beta = 1.0 means equilateral, closer to 0 means degenerate.
    """
    qualities = []
    for tri in tri_indices:
        p1, p2, p3 = pts[tri[0]], pts[tri[1]], pts[tri[2]]
        
        a = np.linalg.norm(p2 - p1)
        b = np.linalg.norm(p3 - p2)
        c = np.linalg.norm(p1 - p3)
        
        # Avoid division by zero for totally flat triangles
        if a * b * c < 1e-9:
            qualities.append(0.0)
            continue
            
        beta = (b + c - a) * (c + a - b) * (a + b - c) / (a * b * c)
        qualities.append(max(0.0, beta))  # Quality shouldn't be negative
    
    return np.array(qualities)

def generate_pygmsh_mesh(contour, ls):
    """Generates ground truth mesh using PyGmsh and returns points and triangles."""
    with pygmsh.geo.Geometry() as geom:
        # contour might have a duplicate last point, PyGmsh wants unique points
        unique_poly = contour[:-1] if np.allclose(contour[0], contour[-1]) else contour
        geom.add_polygon(unique_poly, mesh_size=ls)
        mesh = geom.generate_mesh(verbose=False)
        
    pts = mesh.points[:, :2]
    triangles = []
    if 'triangle' in mesh.cells_dict:
        triangles = mesh.cells_dict['triangle']
    return pts, triangles

# 2. Main Evaluation Script
def evaluate_mesh_quality():
    print("Loading models and preparing data for Quality Analysis...")
    
    # Setup scalers and load models (Re-using logic from pipeline)
    scalers = fit_scalers()
    (scaler_X1, scaler_y1), (scaler_X2, scaler_y2) = scalers
    
    nn1_model = NN1Model(input_size=23)
    nn1_model.load_state_dict(torch.load("nn1_model.pth"))
    nn1_model.eval()

    nn2_model = NN2Model(input_size=31, patch_size=4)
    nn2_model.load_state_dict(torch.load("nn2_model.pth"))
    nn2_model.eval()
    
    # Load dataset to get unique contours
    df = pd.read_csv("nn2_patch_training_data.csv")
    feature_cols = df.columns[:22].tolist()
    unique_contours = df.drop_duplicates(subset=feature_cols)
    print(f"Available unique contours: {len(unique_contours)}")
    
    # Pre-build grid
    grid_pts, patch_indices_list = build_grid_and_patches()

    N_TESTS = len(unique_contours)
    ls_target = 0.20
    test_rows = unique_contours.sample(N_TESTS, random_state=42)
    
    nn_qualities_all = []
    pygmsh_qualities_all = []

    print(f"\nRunning Quality Analysis across {N_TESTS} contours with ls = {ls_target}...")
    
    for idx, row in test_rows.iterrows():
        # Extact contour
        padded_contour, contour_unpadded, _ = get_padded_contour(row)
        
        # --- PYGMSH (GROUND TRUTH) ---
        try:
            pg_pts, pg_tris = generate_pygmsh_mesh(contour_unpadded, ls_target)
            pg_q = calculate_triangle_quality(pg_pts, pg_tris)
            pygmsh_qualities_all.extend(pg_q)
        except Exception as e:
            print(f"PyGmsh failed for a contour: {e}")
            continue

        # --- NN PIPELINE ---
        # Step 1: Predict N_I
        N_I_pred = predict_N_inner(padded_contour, ls_target, nn1_model, scaler_X1, scaler_y1)
        
        # Step 2: Heatmap
        stitched_scores = predict_stitched_scores(
            padded_contour, ls_target, nn2_model, scaler_X2, scaler_y2, grid_pts, patch_indices_list
        )
        
        # Step 3: Select and Interpolate
        inside_mask = points_inside_polygon(grid_pts, contour_unpadded)
        selected_indices = select_constrained_indices(stitched_scores, grid_pts, inside_mask, N_I_pred, ls_target)
        P_I_final = interpolate_final_vertices(
            selected_indices, grid_pts, patch_indices_list,
            nn2_model, scaler_X2, scaler_y2, padded_contour, ls_target,
            inside_mask=inside_mask
        )
        
        # Step 4: Triangulate (Delaunay Fallback with Subdivided Boundary)
        subdivided_contour = subdivide_boundary(contour_unpadded, ls_target)
        
        if P_I_final.shape[0] > 0:
            all_points = np.vstack([subdivided_contour[:-1], P_I_final])
        else:
            all_points = subdivided_contour[:-1]
            
        tri = mtri.Triangulation(all_points[:, 0], all_points[:, 1])
        
        # Filter external triangles
        if P_I_final.shape[0] > 0:
            tri_centers = np.mean(all_points[tri.triangles], axis=1)
            mask = ~points_inside_polygon(tri_centers, contour_unpadded)
            tri_indices = tri.triangles[~mask]
        else:
            tri_indices = tri.triangles
            
        nn_q = calculate_triangle_quality(all_points, tri_indices)
        nn_qualities_all.extend(nn_q)
        
    # --- VISUALIZE RESULTS ---
    print("\n--- RESULTS ---")
    print(f"Total PyGmsh Triangles evaluated: {len(pygmsh_qualities_all)}")
    print(f"Total NN Pipeline Triangles evaluated: {len(nn_qualities_all)}")
    print(f"PyGmsh Average Quality: {np.mean(pygmsh_qualities_all):.4f}")
    print(f"NN Pipeline Average Quality: {np.mean(nn_qualities_all):.4f}")
    
    plt.figure(figsize=(10, 6))
    plt.hist(pygmsh_qualities_all, bins=50, alpha=0.5, label=f"PyGmsh (Avg: {np.mean(pygmsh_qualities_all):.2f})", density=True, color='blue')
    plt.hist(nn_qualities_all, bins=50, alpha=0.5, label=f"NN Pipeline (Avg: {np.mean(nn_qualities_all):.2f})", density=True, color='orange')
    plt.axvline(np.mean(pygmsh_qualities_all), color='blue', linestyle='dashed', linewidth=2)
    plt.axvline(np.mean(nn_qualities_all), color='orange', linestyle='dashed', linewidth=2)
    
    plt.title('Triangle Quality Distribution (1.0 = Equilateral, 0 = Degenerate)')
    plt.xlabel('Triangle Quality (\u03B2)')
    plt.ylabel('Density')
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    evaluate_mesh_quality()
