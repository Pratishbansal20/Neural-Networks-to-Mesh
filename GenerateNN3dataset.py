import numpy as np
import pandas as pd
import pygmsh
from scipy.spatial.distance import cdist
from preprocessing import close_contour, procrustes_transform, generate_polygon
from shapely.geometry import Polygon, Point

# --- Constants ---
MAX_SIDES = 10
MAX_POINTS = MAX_SIDES + 1
MAX_INNER = 10 # Cap inner vertices for fixed size inputs
NUM_SAMPLES = 500
LS_VALUES = [0.1, 0.2, 0.3, 0.4]

# --- Helper Functions ---

def prune_close_points(contour, tol=1e-6):
    cleaned = [contour[0]]
    for p in contour[1:]:
        if np.linalg.norm(p - cleaned[-1]) > tol:
            cleaned.append(p)
    return np.array(cleaned)

def get_triangulation_data(contour, ls):
    """
    Generates mesh using pygmsh and extracts:
    1. Inner vertices P_I
    2. Connection Table A
    """
    poly_pts = contour[:-1].tolist()
    
    try:
        with pygmsh.geo.Geometry() as geom:
            geom.add_polygon(poly_pts, mesh_size=ls)
            mesh = geom.generate_mesh(verbose=False)
            
        points = mesh.points[:, :2] # All points (Boundary + Inner)
        cells = mesh.cells_dict.get("triangle")
        
        if cells is None: return None, None
        
        # Identify Inner Vertices
        boundary_set = {tuple(np.round(p, 6)) for p in poly_pts}
        inner_indices = []
        boundary_indices = []
        
        # Map mesh point index -> "Local" index
        # Local Indexing: 
        # 0..MAX_POINTS-1 : Contour Points (padded)
        # MAX_POINTS..MAX_POINTS+MAX_INNER-1 : Inner Points (padded)
        
        # We need to map the mesh points to our ordered Contour and Inner lists.
        # 1. Match mesh points to original Contour points
        mesh_idx_to_local_idx = {}
        
        # Function to find closest point in a list
        def find_closest(pt, pt_list):
            dists = np.linalg.norm(pt_list - pt, axis=1)
            min_idx = np.argmin(dists)
            if dists[min_idx] < 1e-5:
                return min_idx
            return None

        # Separate mesh points into Boundary and Inner
        inner_coords_list = []
        
        for i, pt in enumerate(points):
            # Check if it's a boundary point
            b_idx = find_closest(pt, contour[:-1]) # Compare with unclosed contour
            
            if b_idx is not None:
                mesh_idx_to_local_idx[i] = b_idx # 0 to NC-1
            else:
                # It's an inner vertex
                inner_coords_list.append(pt)
                # We will assign local indices later, after we collect all inner verts
        
        inner_coords = np.array(inner_coords_list)
        if len(inner_coords) == 0:
            return np.zeros((0, 2)), np.zeros((MAX_POINTS, MAX_POINTS + MAX_INNER))
            
        # Assign local indices to inner vertices
        # Inner vertices start at MAX_POINTS
        for i, pt in enumerate(points):
             if i not in mesh_idx_to_local_idx:
                 # Find which inner vertex this is
                 in_idx = find_closest(pt, inner_coords)
                 if in_idx is not None:
                     mesh_idx_to_local_idx[i] = MAX_POINTS + in_idx

        # Build Connection Table A
        # Rows: Contour Edges (0..NC-1)
        # Cols: All Vertices (0..NC-1 -> Contour, NC..NC+NI-1 -> Inner)
        # Defined as probability/quality. Here we use binary connectivity (1 if connected, 0 else)
        # or we could compute the quality metric.
        # The paper says: "entries ai,j = P(Fi, vj)". 
        # For training, we can use 1.0 for the actual connection used in the mesh.
        
        # We need to identify edges of the contour.
        # Edge i connects contour vertex i and (i+1)%NC.
        
        connection_table = np.zeros((MAX_POINTS, MAX_POINTS + MAX_INNER), dtype=np.float32)
        
        mesh_points = mesh.points[:, :2]
        nc = len(contour) - 1
        
        for tri in cells:
            for k in range(3):
                u_mesh_idx, v_mesh_idx = tri[k], tri[(k+1)%3]
                w_mesh_idx = tri[(k+2)%3]
                
                pt_u = mesh_points[u_mesh_idx]
                pt_v = mesh_points[v_mesh_idx]
                midpoint = (pt_u + pt_v) / 2.0
                
                # Check which contour edge this (u,v) segment belongs to
                for edge_idx in range(nc):
                    c1, c2 = contour[edge_idx], contour[edge_idx+1]
                    
                    # Bounding box check for midpoint
                    min_x, max_x = min(c1[0], c2[0]), max(c1[0], c2[0])
                    min_y, max_y = min(c1[1], c2[1]), max(c1[1], c2[1])
                    tol = 1e-4
                    
                    if (min_x - tol <= midpoint[0] <= max_x + tol) and \
                       (min_y - tol <= midpoint[1] <= max_y + tol):
                        
                        # Collinearity check using cross product
                        vec1 = midpoint - c1
                        vec2 = c2 - c1
                        cross = vec1[0]*vec2[1] - vec1[1]*vec2[0]
                        
                        if abs(cross) < 1e-4:
                            # Edge (u,v) lies on contour edge_idx
                            # Now we need to map w_mesh_idx to our local indexing (0..NC-1 for contour, NC..NC+NI-1 for inner)
                            pt_w = mesh_points[w_mesh_idx]
                            
                            # Find local index of w
                            w_local = -1
                            
                            # Check if w is a contour point
                            dists_to_c = np.linalg.norm(contour[:-1] - pt_w, axis=1)
                            min_c = np.argmin(dists_to_c)
                            if dists_to_c[min_c] < 1e-4:
                                w_local = min_c
                            else:
                                # Check if w is an inner point
                                if len(inner_coords) > 0:
                                    dists_to_i = np.linalg.norm(inner_coords - pt_w, axis=1)
                                    min_i = np.argmin(dists_to_i)
                                    if dists_to_i[min_i] < 1e-4:
                                        w_local = nc + min_i
                            
                            if w_local != -1:
                                connection_table[edge_idx, w_local] = 1.0
                            
                            break # Found the contour edge, move to next triangle edge
        
        if np.sum(connection_table) == 0:
             # print("DEBUG: Connection table is entirely empty for this mesh. Check indices.")
             pass

        
        return inner_coords, connection_table

    except Exception as e:
        # print(f"Error: {e}")
        return None, None

def main():
    print("Generating NN3 Connection Table data...")
    ref_polygon = generate_polygon(MAX_SIDES, radius=1.0)
    
    rows = []
    
    count = 0
    while count < NUM_SAMPLES:
        sides = np.random.randint(3, MAX_SIDES + 1)
        ls = float(np.random.choice(LS_VALUES))
        
        orig = generate_polygon(sides, radius=np.random.uniform(0.8, 1.2), noise=0.05)
        ref_slice = ref_polygon[:sides+1]
        aligned = procrustes_transform(orig, ref_slice)
        cleaned = prune_close_points(aligned)
        if len(cleaned) < 3: continue
        
        contour = close_contour(cleaned)
        
        # Get Mesh Data
        inner_coords, ax_matrix = get_triangulation_data(contour, ls)
        
        if inner_coords is None or ax_matrix is None: continue
        if len(inner_coords) > MAX_INNER: continue # Skip if too many inner vertices
        
        # Prepare Data Row
        # Inputs: Contour (2*MAX_POINTS), Inner Vertices (2*MAX_INNER)
        # Output: Flattened Connection Table (MAX_POINTS * (MAX_POINTS + MAX_INNER))
        
        # 1. Contour Coords (Pad to MAX_POINTS)
        cont_flat = contour[:-1].flatten().tolist() # Remove closing point
        pad_c = [0.0] * (2 * MAX_POINTS - len(cont_flat))
        
        # 2. Inner Coords (Pad to MAX_INNER)
        inn_flat = inner_coords.flatten().tolist()
        pad_i = [0.0] * (2 * MAX_INNER - len(inn_flat))
        
        # 3. Connection Table (Flatten)
        conn_flat = ax_matrix.flatten().tolist()
        
        # Combine
        row = cont_flat + pad_c + inn_flat + pad_i + conn_flat
        rows.append(row)
        
        count += 1
        if count % 50 == 0:
            print(f"Generated {count}/{NUM_SAMPLES} samples...")
            
    # Save
    # Columns
    cols = []
    for i in range(MAX_POINTS): cols.extend([f"cx{i}", f"cy{i}"])
    for i in range(MAX_INNER): cols.extend([f"ix{i}", f"iy{i}"])
    for i in range(len(conn_flat)): cols.append(f"a{i}")
    
    df = pd.DataFrame(rows, columns=cols)
    df.to_csv("nn3_training_data.csv", index=False)
    print("✅ NN3 data saved to nn3_training_data.csv")

if __name__ == "__main__":
    main()