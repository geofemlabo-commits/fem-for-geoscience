"""1D steady geotherm with groundwater flow: -k T'' + rc_w q_w T' = 0, T(0) = T_0, T(L) = T_L. SI, z down."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

L = 200.0                                 # (1) thickness of the ground [m]
k = 2.5                                   # thermal conductivity [W/m/K]
rc_w = 4.2e6                              # rho_w c_w: heat capacity of water [J/m^3/K]
T_0, T_L = 15.0, 21.0                     # temperature at z = 0 and z = L [deg C]

def exact(x, q_w):                        # q_w: Darcy velocity, positive downward [m/s]
    beta = rc_w * q_w * L / k
    s = x / L if beta == 0 else np.expm1(beta * x / L) / np.expm1(beta)
    return T_0 + (T_L - T_0) * s

def dexact(x, q_w):                       # dT/dz of the exact solution
    beta = rc_w * q_w * L / k
    ds = 1.0 if beta == 0 else beta * np.exp(beta * x / L) / np.expm1(beta)
    return (T_L - T_0) / L * ds

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe, q_w):            # (5) element matrix Ke; fe stays 0 (no heat source)
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, fe = np.zeros((2, 2)), np.zeros(2)
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        Ke += k * np.outer(dN, dN) * w * J                  # diffusion (symmetric)
        Ke += rc_w * q_w * np.outer(N, dN) * w * J          # flow (not symmetric)
    return Ke, fe

def assemble(x, conn, q_w):               # (5) collect (row, col, value), sum on tocsr()
    rows, cols, vals = [], [], []
    F = np.zeros(len(x))
    for idx in conn:
        Ke, fe = element_matrices(x[idx], q_w)
        rows.append(np.repeat(idx, 2))     # [a, a, b, b]
        cols.append(np.tile(idx, 2))       # [a, b, a, b]
        vals.append(Ke.ravel())            # Ke[0,0], Ke[0,1], Ke[1,0], Ke[1,1]
        F[idx] += fe
    n = len(x)
    K = sp.coo_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                     shape=(n, n)).tocsr()   # duplicates are summed here
    return K, F

def apply_bc(K, F, p, ubar):              # (6) p, ubar: arrays of fixed nodes and values
    u0 = np.zeros(len(F))
    u0[p] = ubar
    F = F - K @ u0                        # move the known columns to the right-hand side
    free = np.setdiff1d(np.arange(len(F)), p)
    return K[free][:, free], F[free], free

def solve(ne, q_w):
    x, conn = make_mesh(ne, L)
    p, ubar = np.array([0, ne]), np.array([T_0, T_L])   # both ends are fixed
    Kff, Ff, free = apply_bc(*assemble(x, conn, q_w), p, ubar)
    T = np.zeros(len(x))
    T[p] = ubar
    T[free] = spsolve(Kff, Ff)            # (7) solve the reduced system
    return x, T

def surface_heat_flow(x, T, q_w):         # (8) k dT/dz at z = 0: from the slope and the reaction
    q_slope = k * (T[1] - T[0]) / (x[1] - x[0])
    K, F = assemble(x, make_mesh(len(x) - 1, L)[1], q_w)   # K and F before boundary conditions
    return q_slope, -((K @ T)[0] - F[0])

def peclet(ne, q_w):                      # element Peclet number
    return rc_w * abs(q_w) * (L / ne) / (2 * k)

if __name__ == "__main__":
    np.set_printoptions(suppress=True, linewidth=120)
    z = np.array([50.0, 100.0, 150.0])
    for q_w in (-1e-8, 0.0, 1e-8):
        q0, qL = k * dexact(0.0, q_w) * 1e3, k * dexact(L, q_w) * 1e3
        print(f"q_w = {q_w:+.0e}: beta = {rc_w * q_w * L / k:+.2f}, exact T(50, 100, 150 m) =",
              np.round(exact(z, q_w), 3), f"k dT/dz = {q0:.3f} (top), {qL:.3f} (bottom) mW/m2")
    x, conn = make_mesh(4, L)
    print("K (4 elements) =\n", np.round(assemble(x, conn, 1e-8)[0].toarray(), 4))
    for q_w in (1e-8, -1e-8):
        print(f"T (4 elements, q_w = {q_w:+.0e}) =", np.round(solve(4, q_w)[1], 4))
    print("q_w = +1e-8: nodal error and surface k dT/dz")
    err = []
    for ne in (4, 8, 16, 32, 64):
        x, T = solve(ne, 1e-8)
        err.append(np.abs(T - exact(x, 1e-8)).max())
        rate = f"{np.log2(err[-2] / err[-1]):.2f}" if len(err) > 1 else "   -"
        q_slope, q_reac = surface_heat_flow(x, T, 1e-8)
        print(f"{ne:4d} elements: error {err[-1]:.3e} K, rate {rate},",
              f"{q_slope * 1e3:.3f} (slope), {q_reac * 1e3:.3f} (reaction) mW/m2")
    print("q_w = +1e-7: strong flow, exact T(180 m) =", np.round(exact(180.0, 1e-7), 3))
    for ne in (5, 10, 16, 17, 20, 40, 80):
        x, T = solve(ne, 1e-7)
        print(f"{ne:4d} elements: Pe = {peclet(ne, 1e-7):.3f}, min T = {T.min():.3f},",
              f"nodal error {np.abs(T - exact(x, 1e-7)).max():.3f} K")
    print("T (10 elements) =", np.round(solve(10, 1e-7)[1], 3))
