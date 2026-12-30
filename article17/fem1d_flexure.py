"""1D plate flexure by Hermite FEM: D w'''' + drho g w = q (0 < x < L, w down), w'(0) = 0, D w'''(0) = V0/2. SI units."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

E, nu = 70.0e9, 0.25                      # (1) Young's modulus [Pa], Poisson's ratio
Te = 30.0e3                               # elastic thickness [m]
D = E * Te**3 / (12 * (1 - nu**2))        # flexural rigidity [N m] (not the crust thickness)
drho, g = 3300.0 - 1000.0, 9.8            # mantle minus sea water [kg/m^3], gravity [m/s^2]
V0 = 1.0e13                               # line load at x = 0 [N/m]
L = 1000.0e3                              # length of the model [m]
a = (4 * D / (drho * g))**0.25            # flexural parameter [m]

def q(x):                                 # distributed load [N/m^2]: none
    return 0.0

def exact(x):                             # deflection w of an infinite plate
    return V0 * a**3 / (8 * D) * np.exp(-x / a) * (np.cos(x / a) + np.sin(x / a))

def dexact(x):                            # slope w'
    return -V0 * a**2 / (4 * D) * np.exp(-x / a) * np.sin(x / a)

def mexact(x):                            # bending moment M = -D w''
    return V0 * a / 4 * np.exp(-x / a) * (np.cos(x / a) - np.sin(x / a))

def exact_broken(x):                      # deflection of a plate broken at x = 0
    return V0 * a**3 / (4 * D) * np.exp(-x / a) * np.cos(x / a)

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI, W = np.polynomial.legendre.leggauss(4)   # 4-point Gauss-Legendre points and weights on [-1, 1]

def shape(s, h):                          # Hermite functions N and B = d2N/dx2, s = 0..1 in the element
    N = np.array([1 - 3*s**2 + 2*s**3, h * (s - 2*s**2 + s**3), 3*s**2 - 2*s**3, h * (-s**2 + s**3)])
    B = np.array([-6 + 12*s, h * (-4 + 6*s), 6 - 12*s, h * (-2 + 6*s)]) / h**2
    return N, B

def element_matrices(xe, D=D, kf=drho * g):   # (5) bending + buoyancy Ke and load fe
    h = xe[1] - xe[0]
    J = h / 2.0                            # dx/dxi = h_e / 2
    Ke, fe = np.zeros((4, 4)), np.zeros(4)
    for xi, wt in zip(XI, W):              # wt: Gauss weight (w is the deflection)
        s = (1.0 + xi) / 2.0
        N, B = shape(s, h)
        Ke += (D * np.outer(B, B) + kf * np.outer(N, N)) * wt * J
        fe += q(xe[0] + s * h) * N * wt * J
    return Ke, fe

def assemble(x, conn):                    # (5) collect (row, col, value), sum on tocsr()
    rows, cols, vals = [], [], []
    n = 2 * len(x)                         # two unknowns per node
    F = np.zeros(n)
    for i, j in conn:
        dof = np.array([2*i, 2*i + 1, 2*j, 2*j + 1])   # w_i, t_i, w_j, t_j
        Ke, fe = element_matrices(x[[i, j]])
        rows.append(np.repeat(dof, 4))
        cols.append(np.tile(dof, 4))
        vals.append(Ke.ravel())
        F[dof] += fe
    K = sp.coo_array((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))),
                     shape=(n, n)).tocsr()   # duplicates are summed here
    return K, F

def apply_bc(K, F, p, ubar=0.0):          # (6) half of the line load, then remove the unknowns in list p
    F = F.copy()
    F[0] += V0 / 2                        # shear force: (V0/2) v(0) goes to w of node 0
    u0 = np.zeros(len(F))
    u0[p] = ubar
    F -= K @ u0                           # move the known columns to the right-hand side
    free = np.setdiff1d(np.arange(len(F)), p)
    return K[free][:, free], F[free], free

def solve(ne, L=L, broken=False):
    x, conn = make_mesh(ne, L)
    p = [2*ne, 2*ne + 1]                  # w = 0 and t = 0 at x = L
    if not broken:
        p = [1] + p                       # t = 0 at x = 0 (symmetry)
    Kff, Ff, free = apply_bc(*assemble(x, conn), p)
    u = np.zeros(2 * len(x))
    u[free] = spsolve(Kff, Ff)            # (7) solve the reduced system
    return x, u                           # w = u[0::2], t = u[1::2]

def inside(x, u, m=200):                  # (8) deflection and moment inside the elements
    X, w, M = [], [], []
    for e in range(len(x) - 1):
        h, ue = x[e + 1] - x[e], u[2*e:2*e + 4]
        for s in np.linspace(0.0, 1.0, m + 1):
            N, B = shape(s, h)
            X.append(x[e] + s * h); w.append(N @ ue); M.append(-D * (B @ ue))
    return np.array(X), np.array(w), np.array(M)

def reaction_moment(x, u):                # (9) M at x = 0 from the reaction of unknown 1
    K, F = assemble(x, make_mesh(len(x) - 1, x[-1])[1])   # K and F before boundary conditions
    return (K @ u)[1] - F[1]

if __name__ == "__main__":
    np.set_printoptions(suppress=True, linewidth=130)
    print(f"D = {D:.5e} N m, a = {a / 1e3:.4f} km, w0 = {exact(0.0):.3f} m, w(L) = {exact(L):.4f} m")
    print(f"w = 0 at {0.75 * np.pi * a / 1e3:.3f} km, bulge {-exact(np.pi * a):.3f} m at {np.pi * a / 1e3:.3f} km,"
          f" ratio {np.exp(-np.pi):.4f}")
    X = np.array([0, 50, 100, 150, 200, 300, 400, 500]) * 1e3
    print("x [km]    =", X / 1e3, "\nw [m]     =", np.round(exact(X), 2), "\nw' [mrad] =", np.round(dexact(X) * 1e3, 3))

    print("\nelement with D = 1, h = 1, drho g = 1")
    unit, gauss4, no_load = np.array([0.0, 1.0]), (XI, W), q
    q = lambda x: 1.0
    Kb, fe = element_matrices(unit, 1.0, 0.0)
    q = no_load
    print("Kb =", np.round(Kb, 10).tolist(), "\n420 Kw =", np.round(420 * element_matrices(unit, 0.0, 1.0)[0], 6).tolist(),
          "\nfe (q = 1) =", np.round(fe, 6))
    print("Kb @ [1, 0, 1, 0] =", np.round(Kb @ [1, 0, 1, 0], 10), " Kb @ [0, 1, h, 1] =", np.round(Kb @ [0, 1, 1, 1], 10))
    print("cantilever: tip deflection and slope =", np.linalg.solve(Kb[2:, 2:], [1.0, 0.0]))
    xe = np.array([0.0, 25.0e3])
    print(f"h = 25 km: Kb[0,0] = {element_matrices(xe, D, 0.0)[0][0, 0]:.5e}, Kw[0,0] = {element_matrices(xe, 0.0)[0][0, 0]:.4e} N/m^2")

    print("\nmaximum errors: w at nodes, w inside [m], slope at nodes, moment inside / M(0)")
    for ne in (5, 10, 20, 40, 80, 160):
        x, u = solve(ne)
        X, w, M = inside(x, u)
        print(f"{ne:4d} elements: w(0) = {u[0]:.3f}, {np.abs(u[0::2] - exact(x)).max():.4g}, {np.abs(w - exact(X)).max():.4g},"
              f" {np.abs(u[1::2] - dexact(x)).max():.2e}, {np.abs(M - mexact(X)).max() / mexact(0.0):.2%}")
    XI, W = np.polynomial.legendre.leggauss(2)
    print("2 Gauss points: 420 Kw[0] =", np.round(420 * element_matrices(unit, 0.0, 1.0)[0][0], 2), " errors at nodes:",
          " ".join(f"{np.abs(u[0::2] - exact(x)).max():.3f}" for x, u in map(solve, (10, 20, 40))))
    XI, W = gauss4

    print("\n40 elements")
    x, u = solve(40)
    X, w, M = inside(x, u)
    print("w at nodes, 0 to 250 km =", np.round(u[0:22:2], 3))
    print(f"bulge: node {-u[0::2].min():.1f} m at {x[u[0::2].argmin()] / 1e3:.0f} km, inside {-w.min():.1f} m at {X[w.argmin()] / 1e3:.0f} km")
    print(f"buoyancy = {drho * g * ((X[1:] - X[:-1]) * (w[1:] + w[:-1]) / 2).sum():.4e} N/m, V0/2 = {V0 / 2:.4e} N/m")
    print(f"M(0): exact {mexact(0.0):.5e}, reaction {reaction_moment(x, u):.5e}, from w'' {M[0]:.4e} N")
    print(f"bending stress at the surface = {6 * mexact(0.0) / Te**2 / 1e9:.2f} GPa")

    print("\nmodel cut at a shorter distance, 5 km elements: maximum error at nodes [m]")
    for Lc in (300, 400, 500, 700):
        x, u = solve(Lc // 5, L=Lc * 1e3)
        print(f"  L = {Lc} km: {np.abs(u[0::2] - exact(x)).max():.2f}")
    x, u = solve(192, L=1200.0e3)
    print(f"  L = 1200 km with 6.25 km elements (as 160 elements in 1000 km): {np.abs(u[0::2] - exact(x)).max():.5f}")

    print("\nbroken plate, 40 elements")
    x, u = solve(40, broken=True)
    X, w, M = inside(x, u)
    print(f"exact: w(0) = {exact_broken(0.0):.2f} m, w = 0 at {np.pi * a / 2e3:.2f} km, bulge {-exact_broken(0.75 * np.pi * a):.2f} m"
          f" at {0.75 * np.pi * a / 1e3:.2f} km, ratio {-exact_broken(0.75 * np.pi * a) / exact_broken(0.0):.1%}")
    print(f"FEM: w(0) = {u[0]:.2f} m, bulge {-w.min():.2f} m, slope at x = 0 {u[1] * 1e3:.2f} mrad,"
          f" error at nodes {np.abs(u[0::2] - exact_broken(x)).max():.3f} m")
