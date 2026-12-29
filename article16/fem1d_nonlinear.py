"""1D steady geotherm with k(T) = k0 / (1 + c T): (k T')' + H = 0, T(0) = T_s, k T'(D) = q_m. SI, T in deg C, z down."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

D = 30.0e3                                # (1) crust thickness [m]
k0 = 2.5                                  # thermal conductivity at 0 deg C [W/m/K]
c = 1.0e-3                                # temperature coefficient of k [1/deg C]
H = 1.0e-6                                # radiogenic heat production [W/m^3]
q_m = 0.03                                # heat flow from below (upward) [W/m^2]
T_s = 10.0                                # surface temperature [deg C]

def k(T):                                 # thermal conductivity, T in deg C (not kelvin)
    return k0 / (1.0 + c * T)

def dk(T):                                # dk/dT
    return -c * k0 / (1.0 + c * T)**2

def exact12(x):                           # article 12: constant k = k0
    return T_s + (q_m + H * D) * x / k0 - H * x**2 / (2 * k0)

def exact(x):                             # Kirchhoff transformation
    if c == 0.0:                          # constant k: the limit c -> 0 is article 12
        return exact12(x)
    return ((1.0 + c * T_s) * np.exp(c * (exact12(x) - T_s)) - 1.0) / c

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe, Te):             # (5) Ke, Ce (for Newton) and fe at nodal temperatures Te
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, Ce, fe = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2)
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        T, dT = N @ Te, dN @ Te                             # T and dT/dz at the Gauss point
        Ke += k(T) * np.outer(dN, dN) * w * J
        Ce += dk(T) * dT * np.outer(dN, N) * w * J          # not symmetric
        fe += H * N * w * J
    return Ke, Ce, fe

def assemble(x, conn, T):                 # (5) collect (row, col, value), sum on tocsr()
    rows, cols, kvals, cvals = [], [], [], []
    F = np.zeros(len(x))
    for idx in conn:
        Ke, Ce, fe = element_matrices(x[idx], T[idx])
        rows.append(np.repeat(idx, 2))     # [a, a, b, b]
        cols.append(np.tile(idx, 2))       # [a, b, a, b]
        kvals.append(Ke.ravel())
        cvals.append(Ce.ravel())
        F[idx] += fe
    n = len(x)
    ij = (np.concatenate(rows), np.concatenate(cols))
    K = sp.coo_array((np.concatenate(kvals), ij), shape=(n, n)).tocsr()
    C = sp.coo_array((np.concatenate(cvals), ij), shape=(n, n)).tocsr()
    return K, C, F

def apply_bc(K, F, p=0, ubar=0.0):        # (6) basal heat flow q_m, then remove node p
    F = F.copy()
    F[-1] += q_m                          # Neumann: q_m v(D) goes to the deepest node
    u0 = np.zeros(len(F))
    u0[p] = ubar
    F -= K @ u0                           # move the known column to the right-hand side
    free = np.setdiff1d(np.arange(len(F)), [p])
    return K[free][:, free], F[free], free

def solve(ne, method, T0=None, tol=1e-6, nmax=50):   # (7) method: "picard" or "newton"
    x, conn = make_mesh(ne, D)
    T = exact12(x) if T0 is None else np.full(len(x), T0, dtype=float)   # start from the answer of article 12
    T[0] = T_s
    Ts = [T]                              # Ts[n] is the temperature after n iterations
    for _ in range(nmax):
        K, C, F = assemble(x, conn, T)    # matrices at the current temperature
        T_new = T.copy()
        if method == "picard":
            A, b, free = apply_bc(K, F, ubar=T_s)
            T_new[free] = spsolve(A, b)
        else:
            A, b, free = apply_bc(K + C, F - K @ T, ubar=0.0)   # T[0] is already correct
            T_new[free] += spsolve(A, b)
        change = np.abs(T_new - T).max()
        T = T_new
        Ts.append(T)
        if change < tol:
            return x, np.array(Ts)
    raise RuntimeError(f"no convergence in {nmax} iterations")

def updates(Ts):                          # largest change of temperature in each iteration
    return np.abs(np.diff(Ts, axis=0)).max(axis=1)

def check_newton_matrix(x, conn, T, eps=1e-3):   # K + C against the numerical derivative of K(T) T
    K, C, _ = assemble(x, conn, T)
    A, B = (K + C).toarray(), np.zeros((len(x), len(x)))
    for j in range(len(x)):
        d = np.zeros(len(x))
        d[j] = eps
        B[:, j] = (assemble(x, conn, T + d)[0] @ (T + d) - assemble(x, conn, T - d)[0] @ (T - d)) / (2 * eps)
    return np.abs(A - B).max() / np.abs(A).max()

if __name__ == "__main__":
    print("1 element, 1 Gauss point")
    T = 550.0
    for _ in range(3):
        f, df = (T - 10) / (1 + 0.0005 * (10 + T)) - 540, 1.01 / (1 + 0.0005 * (10 + T))**2
        print(f"  f = {f:.3f}, slope = {df:.5f}, T = {T:.3f} -> {T - f / df:.4f}")
        T -= f / df

    print("\n3 elements at the answer of article 12 (unit 1e-4 W/m^2/K)")
    x, conn = make_mesh(3, D)
    K, C, _ = assemble(x, conn, exact12(x))
    np.set_printoptions(suppress=True)
    print("K =\n", np.round(K.toarray() * 1e4, 2), "\nC =\n", np.round(C.toarray() * 1e4, 3))
    print(f"K + C against numerical derivative: relative difference {check_newton_matrix(x, conn, exact12(x)):.1e}")

    for method in ("picard", "newton"):
        u = updates(solve(30, method)[1])
        print(f"\n30 elements, {method}: {len(u)} iterations, largest update", " ".join(f"{v:.3g}" for v in u))
    print("update / (previous update)^2 =", u[1:] / u[:-1]**2)
    for ne in (30, 120, 480):
        print(f"{ne:4d} elements: iterations", [len(solve(ne, s)[1]) - 1 for s in ("picard", "newton")])
    print("Newton from 10 deg C everywhere:", len(solve(30, "newton", T0=10.0)[1]) - 1)

    print("\nlargest error [deg C]")
    xs = np.linspace(0.0, D, 48001)
    for ne in (3, 6, 12, 24, 30, 48):
        x, Ts = solve(ne, "newton", tol=1e-9)
        print(f"{ne:4d} elements: nodes {np.abs(Ts[-1] - exact(x)).max():.2e},",
              f"inside {np.abs(np.interp(xs, x, Ts[-1]) - exact(xs)).max():.4f}")

    print(f"\n1 element, T(D) with different numbers of Gauss points (exact {exact(D):.4f})")
    for n in (1, 2, 5):
        XI, W = np.polynomial.legendre.leggauss(n)
        print(f"  {n} points: {solve(1, 'newton')[1][-1, -1]:.4f}")
