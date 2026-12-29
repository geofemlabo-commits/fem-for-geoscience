"""1D steady geotherm by FEM: -k T'' = H (0 < z < D, z down), T(0) = T_s, k T'(D) = q_m. SI units."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

D = 30.0e3                                # (1) crust thickness [m]
k = 2.5                                   # thermal conductivity [W/m/K]
H = 1.0e-6                                # radiogenic heat production [W/m^3]
q_m = 0.03                                # heat flow from below (upward) [W/m^2]
T_s = 10.0                                # surface temperature [deg C]

def exact(x):
    return T_s + (q_m + H * D) * x / k - H * x**2 / (2 * k)

def dexact(x):                            # dT/dz of the exact solution
    return (q_m + H * (D - x)) / k

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe):                 # (5) element conductivity Ke and heat fe
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, fe = np.zeros((2, 2)), np.zeros(2)
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        Ke += k * np.outer(dN, dN) * w * J
        fe += H * N * w * J
    return Ke, fe

def assemble(x, conn):                    # (5) collect (row, col, value), sum on tocsr()
    rows, cols, vals = [], [], []
    F = np.zeros(len(x))
    for idx in conn:
        Ke, fe = element_matrices(x[idx])
        rows.append(np.repeat(idx, 2))     # [a, a, b, b]
        cols.append(np.tile(idx, 2))       # [a, b, a, b]
        vals.append(Ke.ravel())            # Ke[0,0], Ke[0,1], Ke[1,0], Ke[1,1]
        F[idx] += fe
    n = len(x)
    K = sp.coo_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                     shape=(n, n)).tocsr()   # duplicates are summed here
    return K, F

def apply_bc(K, F, p=0, ubar=0.0):        # (6) basal heat flow q_m, then remove node p
    F = F.copy()
    F[-1] += q_m                          # Neumann: q_m v(D) goes to the deepest node
    u0 = np.zeros(len(F))
    u0[p] = ubar
    F -= K @ u0                           # move the known column to the right-hand side
    free = np.setdiff1d(np.arange(len(F)), [p])
    return K[free][:, free], F[free], free

def solve(ne):
    x, conn = make_mesh(ne, D)
    Kff, Ff, free = apply_bc(*assemble(x, conn), ubar=T_s)
    T = np.full(len(x), T_s, dtype=float)  # T[0] = T_s
    T[free] = spsolve(Kff, Ff)            # (7) solve the reduced system
    return x, T

def surface_heat_flow(x, T):              # (8) q_s from the top element and from the reaction
    q_slope = k * (T[1] - T[0]) / (x[1] - x[0])
    K, F = assemble(x, make_mesh(len(x) - 1, D)[1])   # K and F before boundary conditions
    r = (K @ T)[0] - F[0]                 # reaction at z = 0 equals -k T'(0) = -q_s
    return q_slope, -r

if __name__ == "__main__":
    np.set_printoptions(precision=4)
    q_s = q_m + H * D
    print(f"exact: T(15 km) = {exact(15e3):.1f}, T(30 km) = {exact(D):.1f} C, "
          f"q_s = {q_s * 1e3:.1f} mW/m2")
    print(f"gradient: surface {dexact(0.0) * 1e3:.1f} K/km, base {dexact(D) * 1e3:.1f} K/km")
    print(f"H = 0: T(30 km) = {T_s + q_m * D / k:.1f} C, q_s = {q_m * 1e3:.1f} mW/m2")

    x, conn = make_mesh(3, D)
    K, F = assemble(x, conn)
    with np.printoptions(formatter={"float": lambda v: f"{v:9.1e}"}):
        print("K (3 elements, before BC) =\n", K.toarray())
    print("F (heat only) =", F, "\nF + q_m at the deepest node =", F + np.r_[0, 0, 0, q_m])
    Kff, Ff, free = apply_bc(K, F, ubar=T_s)
    print("reduced K / 2.5e-4 =\n", Kff.toarray() / 2.5e-4, "\nreduced F =", Ff)
    x, T = solve(3)
    print("T =", T, " nodal error =", f"{np.max(np.abs(T - exact(x))):.1e}")

    xs = np.linspace(0.0, D, 601)         # contains every element midpoint for ne = 1, 3, 6, 30
    print(" ne   h[km]  max err[K]  H h^2/(8k)  q_slope[mW/m2]  q_reaction[mW/m2]  nodal err")
    for ne in (1, 3, 6, 30):
        x, T = solve(ne)
        h = D / ne
        emax = np.max(np.abs(np.interp(xs, x, T) - exact(xs)))
        qa, qb = surface_heat_flow(x, T)
        print(f"{ne:3d}  {h / 1e3:5.1f}  {emax:10.4f}  {H * h**2 / (8 * k):10.4f}"
              f"  {qa * 1e3:14.2f}  {qb * 1e3:17.2f}  {np.max(np.abs(T - exact(x))):.1e}")
