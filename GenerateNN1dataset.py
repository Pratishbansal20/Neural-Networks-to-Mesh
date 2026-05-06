import numpy as np
import pandas as pd
import pygmsh
from preprocessing import close_contour, procrustes_transform, generate_polygon

# --- Constants ---
NUM_SAMPLES = 20000       # Total number of data points to generate
MAX_SIDES = 10           # Max number of sides for a contour
MAX_POINTS = MAX_SIDES + 1 # Max points in a closed contour (N+1)
LS_VALUES = [0.05, 0.1, 0.2, 0.3, 0.4, 0.5] # Possible target edge lengths

# --- Helper Functions for Data Generation ---

def prune_close_points(contour, tol=1e-6):
    """
    Removes sequential points that are too close, which can cause
    issues in meshing libraries.
    """
    cleaned = [contour[0]]
    for p in contour[1:]:
        # Only add point if it's far enough from the *last added* point
        if np.linalg.norm(p - cleaned[-1]) > tol:
            cleaned.append(p)
    return np.array(cleaned)

def count_inner_vertices(contour, ls):
    """
    Uses pygmsh to generate a mesh and count the number of
    "Steiner" (inner) vertices it created. This serves as the
    ground-truth target (NI) for NN1.
    """
    # Drop the duplicated closing point for pygmsh
    poly_pts = contour[:-1].tolist()
    
    try:
        with pygmsh.geo.Geometry() as geom:
            geom.add_polygon(poly_pts, mesh_size=ls)
            mesh = geom.generate_mesh(verbose=False)
        
        # Get all 2D points from the generated mesh
        pts = mesh.points[:, :2]
        
        # Create a "hash set" of the boundary points for fast lookup
        # Rounding to ~6 decimal places to handle floating point issues
        boundary = {tuple(np.round(p, 6)) for p in poly_pts}
        
        # Count points from the mesh that are NOT in the boundary set
        inner_count = 0
        for p in pts:
            if tuple(np.round(p, 6)) not in boundary:
                inner_count += 1
        return inner_count
        
    except Exception as e:
        # Catch potential pygmsh errors (e.g., self-intersecting polygon)
        print(f"Warning: pygmsh error for a sample: {e}. Skipping.")
        return None

def generate_single_sample(ref_polygon):
    """
    Generates one data sample (Contour, ls) and its
    ground-truth label (NI).
    """
    # 1) Randomly pick a polygon complexity and ls
    sides = np.random.randint(3, MAX_SIDES + 1)
    ls = float(np.random.choice(LS_VALUES))
    
    # 2) Generate a noisy contour
    orig = generate_polygon(
        sides,
        radius=np.random.uniform(0.8, 1.2),
        noise=0.05
    )
    
    # 3) Align it to the reference polygon slice using Procrustes
    # The reference must have the same number of points (sides+1)
    ref_slice = ref_polygon[:sides+1]
    aligned = procrustes_transform(orig, ref_slice)
    
    # 4) Clean up near-duplicate points (can result from noise/procrustes)
    cleaned = prune_close_points(aligned)
    if len(cleaned) < 3:
        return None # Invalid geometry
        
    contour = close_contour(cleaned)
    
    # 5) Get ground-truth inner vertex count
    ni = count_inner_vertices(contour, ls)
    
    if ni is None:
        return None # Meshing failed
        
    return contour, ls, ni

def pad_and_format_data(data_samples, max_pts):
    """
    Pads all contour coordinate lists to a fixed length (2 * max_pts)
    so they can be used in a fixed-input NN.
    """
    rows = []
    for (contour, ls_val, ni_val) in data_samples:
        coords = contour.flatten().tolist()
        
        # Calculate padding: (target length) - (current length)
        pad_len = (2 * max_pts) - len(coords)
        
        # Create padding list of zeros
        pad = [0.0] * pad_len
        
        rows.append(coords + pad + [ls_val, ni_val])
    return rows

def main():
    """
    Main function to generate the dataset and save it to CSV.
    """
    print("Generating NN1 training data...")
    
    # Fixed reference for Procrustes (a 10-sided regular polygon)
    ref_polygon = generate_polygon(MAX_SIDES, radius=1.0, noise=0.0)
    
    examples = []
    while len(examples) < NUM_SAMPLES:
        # 1) Generate a single sample
        sample = generate_single_sample(ref_polygon)
        
        # 2) If it was valid (no errors), add it to our list
        if sample is not None:
            examples.append(sample)
        
        if (len(examples) + 1) % 500 == 0:
            print(f"Generated {len(examples)}/{NUM_SAMPLES} valid examples...")

    # 3) Pad all rows to the same length (2 * (MAX_SIDES+1) coords + 2)
    rows = pad_and_format_data(examples, MAX_POINTS)

    # 4) Build column names
    cols = []
    for idx in range(MAX_POINTS):
        cols += [f"x{idx}", f"y{idx}"]
    cols += ["ls", "num_inner_vertices"] # Input 'ls', Target 'num_inner_vertices'

    # 5) Save to CSV
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv("nn1_training_data.csv", index=False)
    print(f"\n✅ Done: saved {len(df)} rows to nn1_training_data.csv")

if __name__ == "__main__":
    main()