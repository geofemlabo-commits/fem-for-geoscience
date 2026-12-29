"""1D FEM with NumPy only: -E u'' = f, u(0) = 0, E u'(L) = t (unit cross-section A = 1)."""
import numpy as np
import matplotlib.pyplot as plt

E, L, f, t = 1.0, 1.0, 1.0, 1.0           # (1) strong form: data of the problem

def exact(x):
    return (t * x + f * (L * x - x**2 / 2)) / E

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe):                 # (5) element stiffness Ke and load fe
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, fe = np.zeros((2, 2)), np.zeros(2)
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        Ke += E * np.outer(dN, dN) * w * J
        fe += f * N * w * J
    return Ke, fe

def assemble(x, conn):                    # (5) add each element into K and F
    K, F = np.zeros((len(x), len(x))), np.zeros(len(x))
    for idx in conn:
        Ke, fe = element_matrices(x[idx])
        K[np.ix_(idx, idx)] += Ke
        F[idx] += fe
    return K, F

def apply_bc(K, F, p=0, ubar=0.0):        # (6) traction t, then u(0) = ubar
    K, F = K.copy(), F.copy()
    F[-1] += t                            # Neumann: t v(L) goes to the last node
    F -= K[:, p] * ubar                   # diagonal replacement (article 8)
    K[p, :], K[:, p] = 0.0, 0.0
    K[p, p], F[p] = 1.0, ubar
    return K, F

def solve(ne):
    x, conn = make_mesh(ne, L)
    K, F = apply_bc(*assemble(x, conn))
    return x, np.linalg.solve(K, F)       # (7) solve K u = F

if __name__ == "__main__":                # (8) post-processing
    np.set_printoptions(precision=4, suppress=True)
    x, conn = make_mesh(3, L)
    K, F = apply_bc(*assemble(x, conn))
    u = np.linalg.solve(K, F)
    print("K =\n", K, "\nF =", F, "\nu =", u, "\nexact =", exact(x))
    xs = np.linspace(0.0, L, 1201)
    for ne in (3, 6, 12):
        xn, un = solve(ne)
        err = np.max(np.abs(np.interp(xs, xn, un) - exact(xs)))
        print(f"ne = {ne:2d}: max error = {err:.5f}, f h^2/(8E) = {f * (L / ne)**2 / (8 * E):.5f}")
    plt.plot(xs, exact(xs), label="exact")
    plt.plot(x, u, "o-", label="FEM (3 elements)")
    plt.xlabel("x"); plt.ylabel("u"); plt.legend()
    plt.savefig("fem1d_result.png", dpi=150)
