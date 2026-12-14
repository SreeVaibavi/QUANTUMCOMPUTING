# Project 20 — Quantum Machine Learning Classifier (QSVC & VQC)

## Project overview
This project compares classical Support Vector Machines with two quantum machine-learning approaches:
- Quantum Support Vector Classifier (QSVC), using a ZZ feature map and fidelity quantum kernel.
- Variational Quantum Classifier (VQC), using a ZZ feature map, RealAmplitudes ansatz, statevector expectation values, and exact parameter-shift gradients.

Datasets:
- `make_moons` (120 samples, 2 features)
- `make_circles` (120 samples, 2 features)
- Wine dataset (classes 0 and 1, reduced to 4 principal components)

## Run in Google Colab
1. Upload `project20_qml.ipynb` to Google Colab.
2. Run the installation cell.
3. Run the remaining cells from top to bottom.
4. Download the generated `outputs/` folder and use the actual results in the PPT.

## Run locally
Use Python 3.10 or later.

```bash
python -m venv .venv
# Windows:
.venv\Scripts\activate
# macOS/Linux:
source .venv/bin/activate

pip install -r requirements.txt
python project20_qml.py
```

## Outputs
The program creates:
- `results.csv` — measured accuracy and execution time
- `*_kernel_heatmap.png` — quantum kernel matrices
- `*_decision_boundaries.png` — decision boundary comparison
- `*_vqc_loss.png` — VQC loss convergence
- `moons_noisy_kernel.png` — noisy AerSimulator kernel visualization
- `.npy` kernel matrices and `run_summary.json`

## Important reproducibility notes
- Results are generated at runtime and may differ slightly with library versions, simulator settings, and optimization convergence.
- The handbook's reference accuracies are targets for comparison, not guaranteed outputs.
- The noisy kernel experiment uses a 12-sample subset to keep the number of simulated circuits manageable. The ideal QSVC experiments use the full training split.
- The VQC uses exact statevector expectation values and parameter-shift gradients with L-BFGS-B. This is a transparent variational training implementation; the optimizer is not COBYLA.
- The noise model applies 1.5% two-qubit depolarizing error to CX gates and 3% symmetric readout error. The noisy kernel is an experimental subset, not a full noisy re-training benchmark.

## AI-use acknowledgement
If you use this generated project, disclose AI assistance according to your internship rules. Read and understand the code, run it yourself, verify all outputs, and be prepared to explain the implementation. Replace `[Your Name]` in the source/PPT with your details.
