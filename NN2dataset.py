import numpy as np
import pandas as pd
import pygmsh
from shapely.geometry import Point, Polygon
from scipy.spatial.distance import cdist

# Import your pre-processing helpers
from preprocessing import close_contour, procrustes_transform, generate_polygon

# --- Constants ---
MAX_SIDES = 10
MAX_POINTS = MAX_SIDES + 1
LS_VALUES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
NUM_SAMPLES = 500  # Number of *contours* to process

# Grid parameters
GRID_RES = 20  # 20x20 grid
BOX_MIN, BOX_MAX = -1.2, 1.2 # Bounding box for all shapes
PATCH_SIZE = 2 # Using 2x2 patches
PENALTY_SCORE = 10.0 # Score for points outside the contour

# --- Helper Functions ---

def prune_close_points(contour, tol=1e-6):
    """Removes sequential points that are too close."""
    cleaned = [contour[0]]
    for p in contour[1:]:
        if np.linalg.norm(p - cleaned[-1]) > tol:
            cleaned.append(p)
    return np.array(cleaned)

def get_inner_vertex_coords(contour, ls):
    """
    Uses pygmsh to generate a mesh and return the coordinates
    of the "Steiner" (inner) vertices.
    """
    poly_pts = contour[:-1].tolist()
    
    try:
        with pygmsh.geo.Geometry() as geom:
            geom.add_polygon(poly_pts, mesh_size=ls)
            # Set verbose=False to suppress pygmsh console output
            mesh = geom.generate_mesh(verbose=False) 
        
        pts = mesh.points[:, :2]
        
        # Create a "hash set" of boundary points for fast lookup
        boundary = {tuple(np.round(p, 6)) for p in poly_pts}
        
        # Collect all points from the mesh that are NOT in the boundary set
        inner_coords = [p for p in pts if tuple(np.round(p, 6)) not in boundary]
        return np.array(inner_coords)
        
    except Exception as e:
        # Catch potential pygmsh errors
        print(f"Warning: pygmsh error: {e}. Skipping sample.")
        return None

def build_grid_points(res=GRID_RES, boxmin=BOX_MIN, boxmax=BOX_MAX):
    """
    Generates a flattened (N*N, 2) array of grid points.
    """
    lin = np.linspace(boxmin, boxmax, res)
    # Use meshgrid and reshape to get (res*res, 2) array
    grid = np.stack(np.meshgrid(lin, lin), axis=-1).reshape(-1, 2)
    return grid

def build_grid_patch_indices(res=GRID_RES):
    """
    Generates a list of indices for all 2x2 patches.
    Each item is [idx_bottom_left, idx_bottom_right, idx_top_left, idx_top_right]
    """
    indices = []
    # Iterate to (res-1) since we are taking 2x2 patches
    for i in range(res - 1):
        for j in range(res - 1):
            # Calculate flat index
            idx = i * res + j 
            # Add the 4 corners of the 2x2 patch
            indices.append([idx, idx + 1, idx + res, idx + res + 1])
    return indices

def score_patch(grid_patch_points, inner_coords, shapely_polygon):
    """
    Scores the 4 points in a grid patch.
    - Score = min distance to any *true* inner vertex.
    - Score = PENALTY_SCORE if the point is outside the contour.
    """
    
    # Check which of the 4 patch points are inside the polygon
    # This is much faster than creating the Polygon object every time
    inside = np.array([shapely_polygon.contains(Point(p)) for p in grid_patch_points])
    
    # If there are no inner vertices (NI=0), any inside point is "bad"
    # but "outside" points are worse.
    if inner_coords.shape[0] == 0:
        scores = np.ones(len(grid_patch_points))
        scores[inside] = 1.0  # Assign a lower (but still bad) score
        scores[~inside] = PENALTY_SCORE
        return scores
        
    # Calculate all-to-all distances between 4 grid pts and N_I inner_coords
    # Result is a (4, N_I) distance matrix
    dmat = cdist(grid_patch_points, inner_coords)
    
    # Find the minimum distance for each grid point (axis=1)
    min_dist = dmat.min(axis=1)
    
    # Apply penalty for points outside the contour
    min_dist[~inside] = PENALTY_SCORE
    
    return min_dist

# --- Main Data Generation ---

def main():
    """
    Generates and saves the training data for NN2.
    """
    print("Generating NN2 patch-based training data...")
    
    # Define a fixed reference polygon for Procrustes
    ref_polygon = generate_polygon(MAX_SIDES, radius=1.0, noise=0.0)
    
    # *** OPTIMIZATION ***
    # Generate the grid and patch indices ONCE, outside the loop.
    # They are the same for every sample.
    grid_all_points = build_grid_points()
    patch_all_indices = build_grid_patch_indices()
    
    print(f"Grid: {GRID_RES}x{GRID_RES} ({len(grid_all_points)} points)")
    print(f"Patches: {len(patch_all_indices)} (2x2) patches to process per contour.")
    
    all_patch_samples = [] # This will store all rows

    for i in range(NUM_SAMPLES):
        # 1) Generate and align a random contour
        sides = np.random.randint(3, MAX_SIDES + 1)
        ls = float(np.random.choice(LS_VALUES))
        
        orig = generate_polygon(sides, radius=np.random.uniform(0.8, 1.2), noise=0.05)
        ref_slice = ref_polygon[:sides+1]
        aligned = procrustes_transform(orig, ref_slice)
        cleaned = prune_close_points(aligned)
        
        if len(cleaned) < 3: continue # Skip degenerate polygons
            
        contour = close_contour(cleaned)
        
        # 2) Get ground-truth inner vertex coordinates
        inner_coords = get_inner_vertex_coords(contour, ls)
        
        if inner_coords is None:
            continue # Skip if pygmsh failed
            
        # 3) Flatten and pad the contour coordinates
        poly_flat = contour.flatten().tolist()
        pad = [0.0] * (2 * MAX_POINTS - len(poly_flat))
        padded_contour = poly_flat + pad
        
        # *** OPTIMIZATION ***
        # Create the Shapely polygon object once per contour
        shapely_poly = Polygon(contour)

        # 4) Iterate over all patches and generate a training row for each
        for patch_idx in patch_all_indices:
            # Get the (4, 2) coordinates of the points in this patch
            patch_pts = grid_all_points[patch_idx]
            
            # Calculate the 4 scores for these points
            scores = score_patch(patch_pts, inner_coords, shapely_poly)
            
            # Build the full row
            # [P_C_flat, ls, P_G_flat, S_G_flat]
            row = (
                padded_contour + 
                [ls] + 
                patch_pts.flatten().tolist() + 
                scores.tolist()
            )
            all_patch_samples.append(row)

        if (i + 1) % 50 == 0:
            print(f"Processed {i+1}/{NUM_SAMPLES} contours... (Total rows: {len(all_patch_samples)})")

    # --- 5. Save dataset to CSV ---
    
    # Build column names
    contour_cols = []
    for idx in range(MAX_POINTS):
        contour_cols += [f"x{idx}", f"y{idx}"]

    # Input features: ls + grid point coords
    feature_cols = ["ls"]
    for k in range(PATCH_SIZE**2):
        feature_cols += [f"gx{k}", f"gy{k}"] # Grid point coords (inputs)
        
    # Target labels: scores
    label_cols = []
    for k in range(PATCH_SIZE**2):
        label_cols += [f"score{k}"] # Scores (outputs)

    all_cols = contour_cols + feature_cols + label_cols
    
    # Create and save DataFrame
    df = pd.DataFrame(all_patch_samples, columns=all_cols)
    df.to_csv("nn2_patch_training_data.csv", index=False)
    print(f"\n✅ Done: Saved {len(df)} rows to nn2_patch_training_data.csv")

if __name__ == "__main__":
    main()