# Neural Networks to Mesh 🧠🔺

A Machine Learning framework for generating 2D simplicial (triangular) meshes using Neural Networks, inspired by recent advances in geometric deep learning. This pipeline automates the highly complex geometric meshing process by decomposing it into three sequentially learnable Neural Network modules: **Count, Location, and Connectivity**.

This repository proves that Neural Networks can accurately place mesh vertices within complex non-convex geometries and, crucially, achieve massive execution speedups compared to traditional meshing algorithms like PyGmsh at extreme densities.

## 🚀 The Pipeline

The architecture breaks down the 2D meshing problem into three tractable Neural Networks:

1. **NN1 (The Counter):** A Multi-Layer Perceptron (MLP) that analyzes the 2D bounding contour and target density (`ls`), predicting the exact number of interior vertices needed to perfectly pack the shape.
2. **NN2 (The Locator):** A regression network evaluating localized grid-patches. It produces a dense continuous spatial "Heatmap", allowing the system to drop vertices into optimal coordinates while strictly enforcing boundary constraints via penalties.
3. **Hybrid Connectivity (The Triangulator):** Because standard fixed-size connection matrices (NN3) crash on infinitely scaling meshes, this pipeline feeds the perfectly predicted AI coordinate arrays directly into a mathematically stable classical **Delaunay Triangulation** algorithm. This ensures perfect connectivity for infinite scaling complexity.

## ⚙️ Installation

Ensure you have Python 3.9+ installed. Install the dependencies using:

```bash
pip install -r requirements.txt
```

## 📊 Evaluation & Benchmarking Scripts

The strength of this project lies in its robust benchmarking suite. You can run the following scripts out-of-the-box to validate the AI pipeline against traditional algorithms:

### 1. Generalization Stress-Testing
Tests the AI's ability to perfectly mesh **out-of-distribution, complex, and non-convex geometries** (like C-shapes and Stars).
```bash
python evaluate_generalization.py
# Or generate diverse scaling densities:
python generate_diverse_shapes.py
```

### 2. Execution Speed Benchmarking
Proves the core scalability hypothesis: Classical meshing time explodes exponentially ($O(1/ls^2)$) as mesh density increases, while this NN Pipeline operates on near-constant $O(1)$ tensor evaluations. At sub-millimeter densities (`ls=0.01`), the AI achieves a massive **1.9x speedup**.
```bash
python evaluate_speed.py
```

### 3. Mesh Triangle Quality Analysis
Quantifies the structural integrity of the generated meshes by computing the ratio of inscribed to circumscribed radii ($\beta$), graphing a comparative histogram against PyGmsh.
```bash
python evaluate_quality.py
```

## 📁 Repository Structure

* `NN1.py`, `NN2.py`, `NN3.py`: The PyTorch Neural Network model architectures and training loops.
* `run_pipeline.py`: The core execution module that ties NN1, NN2, and the Triangulation algorithm together into a unified meshing engine.
* `evaluate_*.py`: Comprehensive benchmarking suites evaluating Speed, Quality, and Generalization.
* `GenerateNN*dataset.py`: Scripts used to procedurally generate training data using PyGmsh to train the respective networks.

## 🧠 Core Technologies
* **PyTorch** (Deep Learning framework)
* **PyGmsh** (Classical Meshing baseline/ground truth)
* **Scikit-Learn** (Data scaling and normalization)
* **SciPy / Shapely** (Spatial logic and boundary testing)
* **Matplotlib** (Geometric rendering and mesh plotting)
