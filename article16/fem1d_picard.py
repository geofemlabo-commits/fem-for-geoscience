"""1D steady geotherm with k(T) = k0 / (1 + c T), solved by Picard iteration. SI, T in deg C, z down."""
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

def exact12(x):                           # article 12: constant k = k0
    return T_s + (q_m + H * D) * x / k0 - H * x**2 / (2 * k0)

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe, Te):             # (5) Ke and fe at nodal temperatures Te
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, fe = np.zeros((2, 2)), np.zeros(2)
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        Ke += k(N @ Te) * np.outer(dN, dN) * w * J          # k at the Gauss point
        fe += H * N * w * J
    return Ke, fe

def assemble(x, conn, T):                 # (5) collect (row, col, value), sum on tocsr()
    rows, cols, vals = [], [], []
    F = np.zeros(len(x))
    for idx in conn:
        Ke, fe = element_matrices(x[idx], T[idx])
        rows.append(np.repeat(idx, 2))     # [a, a, b, b]
        cols.append(np.tile(idx, 2))       # [a, b, a, b]
        vals.append(Ke.ravel())
        F[idx] += fe
    ij = (np.concatenate(rows), np.concatenate(cols))
    K = sp.coo_array((np.concatenate(vals), ij), shape=(len(x), len(x))).tocsr()
    return K, F

def apply_bc(K, F, p=0, ubar=0.0):        # (6) basal heat flow q_m, then remove node p
    F = F.copy()
    F[-1] += q_m                          # Neumann: q_m v(D) goes to the deepest node
    u0 = np.zeros(len(F))
    u0[p] = ubar
    F -= K @ u0                           # move the known column to the right-hand side
    free = np.setdiff1d(np.arange(len(F)), [p])
    return K[free][:, free], F[free], free

def solve(ne, T0=None, tol=1e-6, nmax=50):   # (7) Picard iteration
    x, conn = make_mesh(ne, D)
    T = exact12(x) if T0 is None else np.full(len(x), T0, dtype=float)   # start from the answer of article 12
    T[0] = T_s
    Ts = [T]                              # Ts[n] is the temperature after n iterations
    for _ in range(nmax):
        K, F = assemble(x, conn, T)       # k from the previous temperature
        A, b, free = apply_bc(K, F, ubar=T_s)
        T_new = T.copy()
        T_new[free] = spsolve(A, b)
        change = np.abs(T_new - T).max()
        T = T_new
        Ts.append(T)
        if change < tol:
            return x, np.array(Ts)
    raise RuntimeError(f"no convergence in {nmax} iterations")

def surface_heat_flow(x, T):              # (8) q_s from the reaction at the surface node
    K, F = assemble(x, make_mesh(len(x) - 1, D)[1], T)      # before boundary conditions
    return -((K @ T)[0] - F[0])

if __name__ == "__main__":
    T = [550.0]                           # 1 element, 1 Gauss point
    for _ in range(4):
        T.append(552.7 + 0.27 * T[-1])
    print("1 element:", np.round(T, 2), " answer:", round(552.7 / 0.73, 2))

    x, Ts = solve(30)
    T = Ts[-1]
    print(f"\n30 elements: {len(Ts) - 1} iterations")
    for n in range(1, len(Ts)):
        print(f"  {n}: largest update {np.abs(Ts[n] - Ts[n - 1]).max():.3g}, T(D) = {Ts[n][-1]:.3f}")
    print("iterations from 10 deg C everywhere:", len(solve(30, T0=10.0)[1]) - 1)

    print(f"\nsurface heat flow {surface_heat_flow(x, T) * 1e3:.3f} mW/m2")
    slope = (q_m + H * (D - x)) / k(T)    # heat flow / k
    print(" z [km]  T, constant k      T, k(T)       k   slope [deg C/km]")
    for i in (0, 10, 20, 30):
        print(f"{x[i] / 1e3:7.0f} {exact12(x[i]):15.1f} {T[i]:12.1f} {k(T[i]):7.2f} {slope[i] * 1e3:18.1f}")

    k_fit = k0 * (exact12(D) - T_s) / (T[-1] - T_s)         # constant k that gives the same T(D)
    d = T_s + (exact12(x) - T_s) * k0 / k_fit - T
    print(f"constant k = {k_fit:.2f} gives the same T(D), but is up to {d.max():.0f} deg C too hot"
          f" at {x[d.argmax()] / 1e3:.0f} km")
