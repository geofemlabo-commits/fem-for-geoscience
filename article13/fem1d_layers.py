"""1D steady geotherm in a layered crust: -(k T')' = H, T(0) = T_s, k T'(D) = q_m. SI units, z down."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

z_if = np.array([0.0, 15.0e3, 30.0e3])    # (1) layer boundaries [0, D1, D] [m]
k_lay = np.array([3.0, 2.0])              # thermal conductivity of each layer [W/m/K]
H_lay = np.array([1.6e-6, 0.4e-6])        # heat production of each layer [W/m^3]
q_m = 0.03                                # heat flow from below (upward) [W/m^2]
T_s = 10.0                                # surface temperature [deg C]

def qexact(x):                            # heat flow k dT/dz: q_m plus the heat produced below x
    q = q_m
    for a, b, H in zip(z_if[:-1], z_if[1:], H_lay):
        q = q + H * (b - np.clip(x, a, b))
    return q

def exact(x):                             # add up the temperature rise layer by layer
    T = T_s
    for a, b, k, H in zip(z_if[:-1], z_if[1:], k_lay, H_lay):
        dz = np.clip(x, a, b) - a         # depth below the top of this layer
        T = T + (qexact(a) * dz - H * dz**2 / 2) / k
    return T

def dexact(x):                            # dT/dz (just below the boundary if x is on it)
    return qexact(x) / k_lay[np.searchsorted(z_if[1:-1], x, side="right")]

def make_mesh(ne, L):                     # (4) uniform mesh (article 12)
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

def make_mesh_layers(z_if, ne_layer):     # (4) mesh with a node on every layer boundary
    if len(ne_layer) != len(z_if) - 1:    # zip would silently drop the deeper layers
        raise ValueError("ne_layer needs one element count per layer")
    x = np.concatenate([np.linspace(a, b, n + 1)[:-1]
                        for a, b, n in zip(z_if[:-1], z_if[1:], ne_layer)] + [z_if[-1:]])
    conn = np.array([[e, e + 1] for e in range(len(x) - 1)])
    layer = np.repeat(np.arange(len(ne_layer)), ne_layer)   # layer number of each element
    return x, conn, layer

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe, k, H):          # (5) element conductivity Ke and heat fe
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, fe = np.zeros((2, 2)), np.zeros(2)
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        Ke += k * np.outer(dN, dN) * w * J
        fe += H * N * w * J
    return Ke, fe

def assemble(x, conn, ke, He):           # (5) collect (row, col, value), sum on tocsr()
    rows, cols, vals = [], [], []
    F = np.zeros(len(x))
    for idx, k, H in zip(conn, ke, He):    # each element brings its own k and H
        Ke, fe = element_matrices(x[idx], k, H)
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

def solve(x, conn, ke, He):
    Kff, Ff, free = apply_bc(*assemble(x, conn, ke, He), ubar=T_s)
    T = np.full(len(x), T_s, dtype=float)  # T[0] = T_s
    T[free] = spsolve(Kff, Ff)            # (7) solve the reduced system
    return T

def surface_heat_flow(x, conn, ke, He, T):  # (8) q_s from the reaction at z = 0
    K, F = assemble(x, conn, ke, He)      # K and F before boundary conditions
    return -((K @ T)[0] - F[0])

if __name__ == "__main__":
    print("exact T at 5, 10, ..., 30 km:", np.round(exact(np.arange(5e3, 31e3, 5e3)), 3))
    x, conn, layer = make_mesh_layers(z_if, [1, 1])
    K, F = assemble(x, conn, k_lay[layer], H_lay[layer])
    print("K =\n", K.toarray(), "\nF =", F + np.array([0.0, 0.0, q_m]))
    print("node on the boundary")
    for n in (1, 2, 3, 5, 15):            # number of elements in each layer
        x, conn, layer = make_mesh_layers(z_if, [n, n])
        ke, He = k_lay[layer], H_lay[layer]
        T = solve(x, conn, ke, He)
        q = ke * np.diff(T) / np.diff(x)  # heat flow in each element
        mid = (x[:-1] + x[1:]) / 2
        print(f"{2 * n:4d} elements: nodal error {np.abs(T - exact(x)).max():.1e} K, inside",
              f"{np.abs(np.interp(mid, x, T) - exact(mid)).max():.4f} K, q_s = {q[0] * 1e3:.1f} (slope),",
              f"{surface_heat_flow(x, conn, ke, He, T) * 1e3:.1f} (reaction) mW/m2")
        if n in (1, 3):
            print("     T =", np.round(T, 3), " q =", np.round(q * 1e3, 3))
    print("boundary inside the middle element")
    for ne in (3, 5, 9, 17, 33, 65, 129):
        x, conn = make_mesh(ne, z_if[-1])
        for name, first in (("upper", ne // 2 + 1), ("lower", ne // 2)):
            layer = (np.arange(ne) >= first).astype(int)   # first element of the lower crust
            ke, He = k_lay[layer], H_lay[layer]
            T = solve(x, conn, ke, He)
            print(f"{ne:4d} elements ({name}): nodal error {np.abs(T - exact(x)).max():.3f} K,",
                  f"q_s = {surface_heat_flow(x, conn, ke, He, T) * 1e3:.2f} mW/m2",
                  np.round(T, 3) if ne == 3 else "")
