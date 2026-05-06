import numpy as np
import pygmsh

contour = np.array([
    [1.0, 0.0],
    [0.0, 1.0],
    [-1.0, 0.0],
    [0.0, -1.0],
    [1.0, 0.0]
])

print("Contour coordinates:")
print(contour)

with pygmsh.geo.Geometry() as geom:
    poly = geom.add_polygon(contour, mesh_size=0.5)
    mesh = geom.generate_mesh(dim=2)

points = mesh.points[:, :2]
cells = mesh.cells_dict.get('triangle', [])

print(f"\nGenerated {len(points)} points and {len(cells)} triangles.")

connection_table = np.zeros((4, 8), dtype=int)
nc = 4

for tri in cells:
    print(f"\nTriangle: {tri}")
    pts = points[tri]
    
    for k in range(3):
        u_idx, v_idx = tri[k], tri[(k+1)%3]
        w_idx = tri[(k+2)%3]
        
        pt_u, pt_v = pts[k], pts[(k+1)%3]
        midpoint = (pt_u + pt_v) / 2.0
        
        # print(f"  Edge {u_idx}-{v_idx}, Midpoint: {midpoint}")
        
        for edge_idx in range(nc):
            c1, c2 = contour[edge_idx], contour[edge_idx+1]
            # Simple bounding box check on midpoint
            min_x, max_x = min(c1[0], c2[0]), max(c1[0], c2[0])
            min_y, max_y = min(c1[1], c2[1]), max(c1[1], c2[1])
            
            # small tol
            tol = 1e-4
            if (min_x - tol <= midpoint[0] <= max_x + tol) and \
               (min_y - tol <= midpoint[1] <= max_y + tol):
                
                # Check collinearity: cross product of (midpoint-c1) and (c2-c1)
                vec1 = midpoint - c1
                vec2 = c2 - c1
                cross = vec1[0]*vec2[1] - vec1[1]*vec2[0]
                
                if abs(cross) < 1e-4:
                    print(f"    -> Edge {u_idx}-{v_idx} lies on contour edge {edge_idx}!")
                    # Just to prove it triggers:
                    connection_table[edge_idx, w_idx % 8] = 1

print("\nFinal table sum (should be > 0):", np.sum(connection_table))
