import numpy as np

def test_vqe_simple():
    from simulator import VQESolver, simple_ansatz

    # Simple 2-qubit Hamiltonian
    n_qubits = 2
    dim = 2 ** n_qubits

    # H = J * XX + h * (Z1 + Z2)
    J = 1.0
    h = 0.5
    H = np.zeros((dim, dim), dtype=complex)

    XX = np.kron(np.array([[0, 1], [1, 0]], dtype=complex), np.array([[0, 1], [1, 0]], dtype=complex))
    H += J * XX / 4

    Z = np.array([[1, 0], [0, -1]], dtype=complex)
    Z1 = np.kron(Z, np.eye(2, dtype=complex))
    Z2 = np.kron(np.eye(2, dtype=complex), Z)
    H += h * (Z1 + Z2) / 2

    # Solve with VQE
    n_parameters = 6
    vqe = VQESolver(H, n_parameters)

    optimal_energy, optimal_params = vqe.minimize(
        state_preparation=lambda params: simple_ansatz(params, n_qubits),
        max_iter=50, learning_rate=0.05
    )

    exact_energy = np.linalg.eigvalsh(H).min()
    error = abs(optimal_energy - exact_energy)

    print(f"VQE energy: {optimal_energy:.4f}, Exact: {exact_energy:.4f}, Error: {error:.4f}")
    assert error < 0.5, f"VQE error too large: {error}"
    print("VQE test passed successfully!")


def test_qaoa_simple():
    from simulator import QAOASolver

    # Max-cut on a triangle graph (3 nodes)
    # Cost function: sum of (1 - Z_i Z_j) / 2 for each edge
    # For triangle: edges (0,1), (1,2), (2,0)
    n_qubits = 3
    dim = 2 ** n_qubits

    # Cost Hamiltonian: diagonal in Z basis
    # Lower energy = better solution
    C = np.zeros((dim, dim))
    # For each edge (i,j), add term (1 - Z_i Z_j)/2
    # In Z-eigenbasis, Z_i Z_j eigenvalue is (+1) if same, (-1) if different
    # Energy = sum over edges of (1 - Z_i Z_j)/2
    # We want to minimize this, so for each edge we prefer Z_i = Z_j (same)

    # For triangle, best is all same (all 0 or all 1): energy = 0 * 3/2 = 0
    # Or two same, one different: energy = (1-(-1))/2 * 2 = 2 (for 2 edges with diff)
    # Actually let's set up properly: cost = sum_{edges} (1 - Z_i*Z_j)/2

    for i in range(n_qubits):
        for j in range(i + 1, n_qubits):
            # Edge term: (1 - Z_i Z_j)/2
            # Z_i Z_j has eigenvalues +1 (same) or -1 (different)
            # (1 - (+1))/2 = 0, (1 - (-1))/2 = 1
            # So we pay 0 if same, 1 if different
            # Add to diagonal of cost matrix
            # We need to add to all basis states |x> the appropriate value
            for basis_state in range(dim):
                # Check if qubit i and j have same Z eigenvalue
                bit_i = (basis_state >> i) & 1
                bit_j = (basis_state >> j) & 1
                same = (bit_i == bit_j)
                energy_contribution = 0.0 if same else 1.0
                C[basis_state, basis_state] += energy_contribution

    solver = QAOASolver(C, n_layers=1)
    probs = solver.solve(max_iter=30)

    # Check that probabilities sum to 1
    assert np.isclose(np.sum(probs), 1.0), "Probabilities must sum to 1"
    print(f"QAOA result probabilities: {probs}")
    print("QAOA test passed successfully!")


if __name__ == "__main__":
    test_vqe_simple()
    test_qaoa_simple()
