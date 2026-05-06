import numpy as np
import matplotlib.pyplot as plt
import torch
import matplotlib.tri as mtri
import pygmsh

# Import our custom modules
from NN1 import NN1Model
from NN2 import NN2Model
from run_pipeline import (
    points_inside_polygon, predict_N_inner, predict_stitched_scores, 
    select_constrained_indices, interpolate_final_vertices, build_grid_and_patches,
    subdivide_boundary, fit_scalers
)

# 1. GENERATE NOVEL SHAPES
def generate_star_polygon(num_points=5, outer_radius=1.0, inner_radius=0.4):
    """Generates a complex, non-convex star shape."""
    angles = np.linspace(0, 2 * np.pi, 2 * num_points, endpoint=False)
    pts = []
    for i, angle in enumerate(angles):
        r = outer_radius if i % 2 == 0 else inner_radius
        pts.append([r * np.cos(angle), r * np.sin(angle)])
    pts.append(pts[0]) # Close it
    return np.array(pts)

def generate_c_shape():
    """Generates a highly concave C-shape."""
    # Outer box
    pts = np.array([
        [1, 1], [-1, 1], [-1, -1], [1, -1], [1, -0.5], 
        [-0.5, -0.5], [-0.5, 0.5], [1, 0.5], [1, 1]
    ])
    return pts

def pad_general_contour(contour, target_points=11):
    """
    Our networks expect exactly 11 points due to how they were trained.
    For this generalization test, if a shape has > 11 points, we must downsample it,
    OR if it has < 11 points, pad it.
    Wait, the network expects 22 flat coordinates.
    Let's just resample any complex perimeter to exactly 11 vertices for the NN forwarding.
    """
    # Calculate cumulative distance along contour
    diffs = np.diff(contour, axis=0)
    dists = np.linalg.norm(diffs, axis=1)
    cum_dist = np.insert(np.cumsum(dists), 0, 0)
    
    total_dist = cum_dist[-1]
    
    # Resample at 11 even intervals
    # Drop the last point for interpolation, then close it again
    target_dists = np.linspace(0, total_dist, target_points + 1)[:-1]
    
    resampled_x = np.interp(target_dists, cum_dist, contour[:, 0])
    resampled_y = np.interp(target_dists, cum_dist, contour[:, 1])
    
    resampled_contour = np.column_stack((resampled_x, resampled_y))
    
    # Pad to 22 flat (x0, y0, x1, y1...)
    flat = resampled_contour.flatten().astype(np.float32)
    
    # Return both flat padded and the closed unpadded version
    closed_resampled = np.vstack([resampled_contour, resampled_contour[0]])
    return flat, closed_resampled

# 2. EVALUATION FUNCTION
def evaluate_generalization():
    print("Loading models for Generalization Testing...")
    
    scalers = fit_scalers()
    (scaler_X1, scaler_y1), (scaler_X2, scaler_y2) = scalers
    
    nn1_model = NN1Model(input_size=23)
    nn1_model.load_state_dict(torch.load("nn1_model.pth"))
    nn1_model.eval()

    nn2_model = NN2Model(input_size=31, patch_size=4)
    nn2_model.load_state_dict(torch.load("nn2_model.pth"))
    nn2_model.eval()

    grid_pts, patch_indices_list = build_grid_and_patches()

    # Define the complex shapes to test
    shapes_to_test = {
        "5-Point Star": generate_star_polygon(num_points=5),
        "7-Point Star (Highly Concave)": generate_star_polygon(num_points=7, inner_radius=0.2),
        "Square (Simple Baseline)": generate_star_polygon(num_points=4, inner_radius=1.0) # Square is just a star with equal radii
    }

    target_ls = 0.15

    for name, raw_contour in shapes_to_test.items():
        print(f"\n--- Processing Generalization Test: {name} ---")
        
        # Format the complex contour so our NN can read it
        padded_contour, contour_unpadded = pad_general_contour(raw_contour, target_points=11)
        
        # Step 1: Predict N_I
        N_I_pred = predict_N_inner(padded_contour, target_ls, nn1_model, scaler_X1, scaler_y1)
        print(f"NN1 predicted needed internal vertices: {N_I_pred}")
        
        # Step 2: Heatmap
        stitched_scores = predict_stitched_scores(
            padded_contour, target_ls, nn2_model, scaler_X2, scaler_y2, grid_pts, patch_indices_list
        )
        
        # Step 3: Selection
        inside_mask = points_inside_polygon(grid_pts, contour_unpadded)
        selected_indices = select_constrained_indices(stitched_scores, grid_pts, inside_mask, N_I_pred, target_ls)
        print(f"Physically placed vertices: {len(selected_indices)}")
        
        # Step 4: Interpolation
        P_I_final = interpolate_final_vertices(
            selected_indices, grid_pts, patch_indices_list,
            nn2_model, scaler_X2, scaler_y2, padded_contour, target_ls,
            inside_mask=inside_mask
        )
        
        # Plotting the Generalization result!
        subdivided_contour = subdivide_boundary(contour_unpadded, target_ls)
        
        if P_I_final.shape[0] > 0:
            all_points = np.vstack([subdivided_contour[:-1], P_I_final])
        else:
            all_points = subdivided_contour[:-1]
            
        tri = mtri.Triangulation(all_points[:, 0], all_points[:, 1])
        
        if P_I_final.shape[0] > 0:
            tri_centers = np.mean(all_points[tri.triangles], axis=1)
            mask = ~points_inside_polygon(tri_centers, contour_unpadded)
            tri.set_mask(mask)
        
        plt.figure(figsize=(8, 8))
        plt.triplot(tri, 'mo-', lw=1.0, alpha=0.7) # Magenta lines for stress test
        plt.plot(contour_unpadded[:, 0], contour_unpadded[:, 1], 'k-', lw=3, label='Boundary')
        plt.title(f"Generalization Test: {name}\nTarget ls={target_ls} | Placed Vertices={len(selected_indices)}")
        plt.gca().set_aspect('equal')
        plt.legend()
        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    evaluate_generalization()
