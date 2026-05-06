import numpy as np
import pygmsh
from shapely.geometry import Polygon

def close_contour(points):
    """Ensure contour is closed."""
    if not np.allclose(points[0], points[-1]):
        return np.vstack([points, points[0]])
    return points

def generate_polygon(sides, radius=1.0, noise=0.0):
    angles = np.linspace(0, 2*np.pi, sides, endpoint=False)
    x = radius * np.cos(angles) + np.random.uniform(-noise, noise, sides)
    y = radius * np.sin(angles) + np.random.uniform(-noise, noise, sides)
    return np.column_stack((x, y))

# 1. Simple square contour
square = generate_polygon(4)
contour = close_contour(square)

print("Contour Vertices:")
for i, pt in enumerate(contour[:-1]):
    print(f"  {i}: {pt}")

# 2. Triangulate
with pygmsh.geo.Geometry() as geom:
    poly = geom.add_polygon(contour, mesh_size=0.5)
    mesh = geom.generate_mesh(dim=2)

points = mesh.points[:, :2]
cells = mesh.cells_dict.get('triangle', [])

print(f"\nTotal points: {len(points)}")
print("Points array:")
for i, pt in enumerate(points):
    print(f"  Mesh_idx {i}: {pt}")

print("\nTriangles (Cell indices):")
for tri in cells:
    print(f"  {tri}")

print("\n--- Matching Logic Test ---")
nc = len(contour) - 1
for tri in cells:
    # Directly print what we see
    for k in range(3):
        u, v = tri[k], tri[(k+1)%3]
        w = tri[(k+2)%3]
        
        # Check if u, v are contour points (assuming pygmsh puts them first)
        if u < nc and v < nc:
            if (u + 1) % nc == v:
                print(f"Matched Edge {u} ({u}->{v}) connected to {w}")
            elif (v + 1) % nc == u:
                print(f"Matched Edge {v} ({v}->{u}) connected to {w}")
