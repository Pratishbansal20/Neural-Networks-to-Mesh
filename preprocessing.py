import numpy as np
import matplotlib.pyplot as plt
from scipy.linalg import svd

def close_contour(contour):
    """
    Ensure the contour is closed by appending the first point at the end,
    if it isn't already.
    """
    if not np.allclose(contour[0], contour[-1]):
        contour = np.vstack([contour, contour[0]])
    return contour

def procrustes_transform(contour, reference):
    """
    Aligns `contour` to `reference` using Procrustes analysis.
    This normalizes the data, making the learning task easier for the NN.
    
    Steps:
      1) Translating both to have a centroid at (0,0).
      2) Scaling `contour` so its "size" (Frobenius norm) matches `reference`.
      3) Rotating `contour` (via SVD) to best align with `reference`.
    """
    # 1) Center both shapes
    c_mean = contour.mean(axis=0)
    r_mean = reference.mean(axis=0)
    c_centered = contour - c_mean
    r_centered = reference - r_mean

    # 2) Scale contour to match reference norm
    c_norm = np.linalg.norm(c_centered)
    r_norm = np.linalg.norm(r_centered)
    
    # Avoid division by zero if contour is a single point
    if c_norm < 1e-9:
        return contour # Cannot transform, return original
        
    scale = r_norm / c_norm
    c_scaled = c_centered * scale

    # 3) Find best rotation: reference.T @ c_scaled = U*S*V.T
    # The optimal rotation matrix R is U @ V.T
    U, _, Vt = svd(r_centered.T @ c_scaled)
    R = U @ Vt

    # Apply transformation: scale, rotate, and add original mean back
    # (We add r_mean as per the paper, aligning to the reference's position)
    transformed = c_scaled @ R + r_mean
    return transformed

def generate_polygon(sides, radius=1.0, noise=0.0):
    """
    Generate a regular `sides`-gon of given `radius`.
    Optional Gaussian `noise` perturbs each vertex.
    Returns a closed contour (first and last points are identical).
    """
    angles = np.linspace(0, 2*np.pi, sides, endpoint=False)
    pts = np.column_stack((np.cos(angles), np.sin(angles))) * radius
    if noise > 0:
        pts += np.random.normal(0, noise, size=pts.shape)
    
    # Return a closed contour
    return close_contour(pts)

def test_procrustes_with_shapes():
    """
    Visualize the Procrustes alignment for a few test shapes.
    """
    shapes = [4, 5, 7, 9]  # square, pentagon, heptagon, nonagon
    fig, axes = plt.subplots(2, 2, figsize=(10, 10))
    axes = axes.flatten()

    for ax, sides in zip(axes, shapes):
        # Generate a clean reference and a noisy, scaled test shape
        ref = generate_polygon(sides, radius=1.0, noise=0.0)
        test = generate_polygon(sides, radius=np.random.uniform(0.7, 1.3), noise=0.05)

        # Perform Procrustes alignment
        transformed = procrustes_transform(test, ref)

        # Plot all three
        ax.plot(ref[:, 0],         ref[:, 1],         'g--', label='Reference')
        ax.plot(test[:, 0],        test[:, 1],        'r-',  label='Original (Noisy)')
        ax.plot(transformed[:, 0], transformed[:, 1], 'b-',  label='Transformed (Aligned)')

        ax.set_aspect('equal', 'box')
        ax.legend(loc='upper right', fontsize='small')
        ax.set_title(f'{sides}-sided Polygon')

    plt.tight_layout()
    plt.suptitle("Procrustes Alignment Test", fontsize=16, y=1.02)
    plt.show()

if __name__ == '__main__':
    test_procrustes_with_shapes()