"""
Project 20: Quantum Machine Learning Classifier (QSVC & VQC)
Author: [Your Name]
Course: Quantum Computing Virtual Internship

Run in Google Colab or Python 3.10+.
The script creates an outputs/ folder containing metrics, plots, and model evidence.
"""

import os, json, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import make_moons, make_circles, load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, StandardScaler
from sklearn.decomposition import PCA
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay

from qiskit import QuantumCircuit, transpile
from qiskit.circuit.library import zz_feature_map, real_amplitudes
from qiskit.quantum_info import Statevector
from qiskit.primitives import StatevectorSampler
from qiskit_machine_learning.kernels import FidelityQuantumKernel
from qiskit_machine_learning.state_fidelities import ComputeUncompute

RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

def save_plot(name):
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, name), dpi=180, bbox_inches="tight")
    plt.close()

def prepare_binary_dataset(kind="moons"):
    """Prepare a 2-feature binary dataset and scale both features to [0, pi]."""
    if kind == "moons":
        X, y = make_moons(n_samples=120, noise=0.15, random_state=RANDOM_STATE)
    elif kind == "circles":
        X, y = make_circles(n_samples=120, noise=0.10, factor=0.5,
                            random_state=RANDOM_STATE)
    else:
        raise ValueError("kind must be 'moons' or 'circles'")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=RANDOM_STATE, stratify=y
    )
    scaler = MinMaxScaler(feature_range=(0, np.pi))
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)
    return X_train, X_test, y_train, y_test

def prepare_wine_dataset():
    """Binary Wine task: classes 0 and 1, PCA to 4 features, then [0, pi]."""
    wine = load_wine()
    keep = wine.target < 2
    X, y = wine.data[keep], wine.target[keep]
    X = StandardScaler().fit_transform(X)
    X = PCA(n_components=4, random_state=RANDOM_STATE).fit_transform(X)
    X = MinMaxScaler(feature_range=(0, np.pi)).fit_transform(X)
    return train_test_split(X, y, test_size=0.25, random_state=RANDOM_STATE,
                            stratify=y)

def make_quantum_kernel(n_features, reps=2):
    """Fidelity kernel using a ZZ feature map and Qiskit's V2 sampler."""
    feature_map = zz_feature_map(
        feature_dimension=n_features, reps=reps, entanglement="linear"
    )
    sampler = StatevectorSampler(default_shots=2048, seed=RANDOM_STATE)
    fidelity = ComputeUncompute(sampler=sampler)
    kernel = FidelityQuantumKernel(feature_map=feature_map, fidelity=fidelity)
    # FidelityQuantumKernel uses Qiskit's default compute-uncompute fidelity primitive.
    return feature_map, kernel

def evaluate_qsvc(X_train, X_test, y_train, y_test, label):
    feature_map, quantum_kernel = make_quantum_kernel(X_train.shape[1])
    start = time.time()
    K_train = quantum_kernel.evaluate(x_vec=X_train)
    K_test = quantum_kernel.evaluate(x_vec=X_test, y_vec=X_train)
    model = SVC(kernel="precomputed")
    model.fit(K_train, y_train)
    pred = model.predict(K_test)
    elapsed = time.time() - start
    acc = accuracy_score(y_test, pred)

    np.save(os.path.join(OUTPUT_DIR, f"{label}_K_train.npy"), K_train)
    np.save(os.path.join(OUTPUT_DIR, f"{label}_K_test.npy"), K_test)
    plt.figure(figsize=(6, 5))
    order = np.argsort(y_train)
    plt.imshow(K_train[np.ix_(order, order)], cmap="viridis", aspect="auto")
    plt.title(f"{label}: Quantum kernel matrix (class-sorted)")
    plt.xlabel("Training sample"); plt.ylabel("Training sample")
    plt.colorbar(label="Fidelity")
    save_plot(f"{label}_kernel_heatmap.png")

    return {
        "model": model, "feature_map": feature_map, "kernel": quantum_kernel,
        "accuracy": acc, "seconds": elapsed, "predictions": pred,
        "K_train": K_train, "K_test": K_test
    }

def build_vqc_circuit(n_features=2, reps=3):
    """Compose a data feature map and a trainable RealAmplitudes ansatz."""
    from qiskit.circuit import ParameterVector
    feature_map = zz_feature_map(feature_dimension=n_features, reps=2,
                                 entanglement="linear")
    ansatz = real_amplitudes(num_qubits=n_features, reps=reps,
                             entanglement="linear")
    circuit = QuantumCircuit(n_features)
    circuit.compose(feature_map, inplace=True)
    circuit.compose(ansatz, inplace=True)
    return circuit, list(feature_map.parameters), list(ansatz.parameters)

def vqc_expectation(circuit, data_params, weight_params, x, weights):
    """Exact statevector expectation of Z on qubit 0."""
    binding = {p: float(v) for p, v in zip(data_params, x)}
    binding.update({p: float(v) for p, v in zip(weight_params, weights)})
    bound = circuit.assign_parameters(binding, inplace=False)
    state = Statevector.from_instruction(bound)
    # Z expectation on qubit 0: probability(bit 0=0) - probability(bit 0=1).
    probs = state.probabilities(qargs=[0])
    return float(probs[0] - probs[1])

def vqc_loss_and_gradient(weights, circuit, data_params, weight_params, X, y):
    """
    Binary cross-entropy with exact parameter-shift derivatives.
    p(class 1) = (1 - <Z0>) / 2.
    """
    eps = 1e-9
    expectations = np.array([
        vqc_expectation(circuit, data_params, weight_params, x, weights) for x in X
    ])
    probabilities = np.clip((1.0 - expectations) / 2.0, eps, 1-eps)
    loss = -np.mean(y*np.log(probabilities) + (1-y)*np.log(1-probabilities))

    grad = np.zeros_like(weights, dtype=float)
    for k in range(len(weights)):
        plus, minus = weights.copy(), weights.copy()
        plus[k] += np.pi/2
        minus[k] -= np.pi/2
        exp_plus = np.array([
            vqc_expectation(circuit, data_params, weight_params, x, plus) for x in X
        ])
        exp_minus = np.array([
            vqc_expectation(circuit, data_params, weight_params, x, minus) for x in X
        ])
        d_exp = (exp_plus - exp_minus) / 2.0
        d_prob = -0.5 * d_exp
        d_loss_dp = (probabilities - y) / (probabilities * (1-probabilities))
        grad[k] = np.mean(d_loss_dp * d_prob)
    return loss, grad

def train_vqc(X_train, y_train, X_test, y_test, label="moons"):
    from scipy.optimize import minimize
    circuit, data_params, weight_params = build_vqc_circuit(
        n_features=X_train.shape[1], reps=3
    )
    rng = np.random.default_rng(RANDOM_STATE)
    initial = rng.uniform(-0.1, 0.1, size=len(weight_params))
    history = []

    def objective(w):
        loss, grad = vqc_loss_and_gradient(
            w, circuit, data_params, weight_params, X_train, y_train
        )
        history.append(float(loss))
        return loss, grad

    start = time.time()
    result = minimize(objective, initial, method="L-BFGS-B", jac=True,
                      options={"maxiter": 80, "ftol": 1e-7})
    elapsed = time.time() - start
    weights = result.x

    def predict(X):
        scores = [
            vqc_expectation(circuit, data_params, weight_params, x, weights)
            for x in X
        ]
        return (np.array(scores) < 0).astype(int)

    pred = predict(X_test)
    plt.figure(figsize=(7, 4))
    plt.plot(history, linewidth=2)
    plt.title("VQC training loss (parameter-shift gradients)")
    plt.xlabel("Optimizer evaluation"); plt.ylabel("Binary cross-entropy")
    save_plot(f"{label}_vqc_loss.png")
    return {
        "accuracy": accuracy_score(y_test, pred), "seconds": elapsed,
        "predictions": pred, "weights": weights, "history": history,
        "optimizer_success": bool(result.success), "optimizer_message": str(result.message),
        "circuit": circuit
    }

def plot_decision_boundaries(X_train, y_train, models, label="moons"):
    """Plot classical RBF and quantum decision regions on a 2-D grid."""
    xx, yy = np.meshgrid(np.linspace(0, np.pi, 35),
                         np.linspace(0, np.pi, 35))
    grid = np.c_[xx.ravel(), yy.ravel()]
    fig, axes = plt.subplots(1, len(models), figsize=(5*len(models), 4))
    if len(models) == 1:
        axes = [axes]
    for ax, (name, model_info) in zip(axes, models.items()):
        if name == "RBF SVM":
            z = model_info.predict(grid)
        else:
            qkernel = model_info["kernel"]
            K_grid = qkernel.evaluate(x_vec=grid, y_vec=X_train)
            z = model_info["model"].predict(K_grid)
        ax.contourf(xx, yy, z.reshape(xx.shape), alpha=0.25, levels=[-0.5,0.5,1.5])
        ax.scatter(X_train[:,0], X_train[:,1], c=y_train, edgecolors="k", s=22)
        ax.set_title(name); ax.set_xlabel("Feature 1"); ax.set_ylabel("Feature 2")
    fig.suptitle(f"{label}: decision-boundary comparison")
    save_plot(f"{label}_decision_boundaries.png")

def build_noise_model():
    from qiskit_aer.noise import NoiseModel, depolarizing_error, ReadoutError
    noise_model = NoiseModel()
    noise_model.add_all_qubit_quantum_error(
        depolarizing_error(0.015, 2), ["cx"]
    )
    readout = ReadoutError([[0.97, 0.03], [0.03, 0.97]])
    noise_model.add_all_qubit_readout_error(readout)
    return noise_model

def noisy_overlap_kernel(X, feature_map, shots=2048):
    """
    Compute a small noisy Gram matrix using explicit compute-uncompute circuits.
    This experiment is intentionally kept to a compact subset for runtime.
    """
    from qiskit_aer import AerSimulator
    noise_model = build_noise_model()
    backend = AerSimulator(noise_model=noise_model)
    n = len(X)
    K = np.zeros((n, n), dtype=float)
    circuits, pairs = [], []
    params = list(feature_map.parameters)
    for i in range(n):
        for j in range(i, n):
            qc = QuantumCircuit(feature_map.num_qubits, feature_map.num_qubits)
            ci = feature_map.assign_parameters(
                {p: float(v) for p, v in zip(params, X[i])}, inplace=False
            )
            cj = feature_map.assign_parameters(
                {p: float(v) for p, v in zip(params, X[j])}, inplace=False
            )
            qc.compose(ci, inplace=True)
            qc.compose(cj.inverse(), inplace=True)
            qc.measure(range(feature_map.num_qubits), range(feature_map.num_qubits))
            circuits.append(qc); pairs.append((i, j))
    compiled = transpile(circuits, backend)
    result = backend.run(compiled, shots=shots).result()
    for index, (i, j) in enumerate(pairs):
        counts = result.get_counts(index)
        zero_count = counts.get("0"*feature_map.num_qubits, 0)
        value = zero_count / shots
        K[i, j] = K[j, i] = value
    return K

def main():
    rows = []
    print("PROJECT 20: QUANTUM MACHINE LEARNING CLASSIFIER")
    print("Preparing Make Moons dataset...")
    Xtr, Xte, ytr, yte = prepare_binary_dataset("moons")

    # Classical baselines
    for kernel_name in ["linear", "rbf"]:
        start = time.time()
        clf = SVC(kernel=kernel_name)
        clf.fit(Xtr, ytr)
        pred = clf.predict(Xte)
        rows.append({"Dataset":"make_moons", "Model":f"Classical {kernel_name.upper()} SVM",
                     "Accuracy":accuracy_score(yte,pred), "Time_seconds":time.time()-start})

    print("Training QSVC on Make Moons...")
    qsvc_moons = evaluate_qsvc(Xtr, Xte, ytr, yte, "moons")
    rows.append({"Dataset":"make_moons","Model":"Quantum QSVC",
                 "Accuracy":qsvc_moons["accuracy"],"Time_seconds":qsvc_moons["seconds"]})

    print("Training VQC on Make Moons (exact statevector + parameter shift)...")
    vqc = train_vqc(Xtr, ytr, Xte, yte, "moons")
    rows.append({"Dataset":"make_moons","Model":"VQC",
                 "Accuracy":vqc["accuracy"],"Time_seconds":vqc["seconds"]})

    rbf = SVC(kernel="rbf").fit(Xtr, ytr)
    plot_decision_boundaries(Xtr, ytr,
        {"RBF SVM":rbf, "QSVC":qsvc_moons}, "moons")

    print("Evaluating Make Circles...")
    Ctr, Cte, cytr, cyte = prepare_binary_dataset("circles")
    for kernel_name in ["linear", "rbf"]:
        start=time.time(); clf=SVC(kernel=kernel_name).fit(Ctr,cytr)
        pred=clf.predict(Cte)
        rows.append({"Dataset":"make_circles","Model":f"Classical {kernel_name.upper()} SVM",
                     "Accuracy":accuracy_score(cyte,pred),"Time_seconds":time.time()-start})
    qsvc_circles = evaluate_qsvc(Ctr,Cte,cytr,cyte,"circles")
    rows.append({"Dataset":"make_circles","Model":"Quantum QSVC",
                 "Accuracy":qsvc_circles["accuracy"],"Time_seconds":qsvc_circles["seconds"]})

    print("Evaluating Wine (classes 0 and 1, PCA=4)...")
    Wtr,Wte,wytr,wyte=prepare_wine_dataset()
    for kernel_name in ["linear","rbf"]:
        start=time.time(); clf=SVC(kernel=kernel_name).fit(Wtr,wytr)
        pred=clf.predict(Wte)
        rows.append({"Dataset":"wine_binary_pca4","Model":f"Classical {kernel_name.upper()} SVM",
                     "Accuracy":accuracy_score(wyte,pred),"Time_seconds":time.time()-start})
    qsvc_wine=evaluate_qsvc(Wtr,Wte,wytr,wyte,"wine")
    rows.append({"Dataset":"wine_binary_pca4","Model":"Quantum QSVC",
                 "Accuracy":qsvc_wine["accuracy"],"Time_seconds":qsvc_wine["seconds"]})

    # Small noisy experiment (subsample to keep simulator runtime manageable).
    print("Running noisy AerSimulator kernel experiment on 12 Make Moons training samples...")
    subset = Xtr[:12]
    noisy_K = noisy_overlap_kernel(subset, qsvc_moons["feature_map"], shots=2048)
    np.save(os.path.join(OUTPUT_DIR,"moons_noisy_kernel_12.npy"), noisy_K)
    plt.figure(figsize=(5,4)); plt.imshow(noisy_K, vmin=0, vmax=1, cmap="magma")
    plt.title("Noisy quantum kernel (12-sample subset)")
    plt.xlabel("Sample"); plt.ylabel("Sample"); plt.colorbar(label="Measured |00> probability")
    save_plot("moons_noisy_kernel.png")

    results = pd.DataFrame(rows)
    results.to_csv(os.path.join(OUTPUT_DIR,"results.csv"),index=False)
    with open(os.path.join(OUTPUT_DIR,"run_summary.json"),"w") as f:
        json.dump({"vqc_optimizer_success":vqc["optimizer_success"],
                   "vqc_optimizer_message":vqc["optimizer_message"],
                   "vqc_parameter_count":len(vqc["weights"]),
                   "noisy_kernel_shots":2048,
                   "noisy_kernel_subset_size":12},f,indent=2)

    print("\nRESULTS")
    print(results.to_string(index=False))
    print("\nSaved plots, kernel matrices, results.csv and run_summary.json in:", OUTPUT_DIR)
    print("Note: use these measured outputs in the PPT; do not copy handbook benchmark values as your results.")

if __name__ == "__main__":
    main()
