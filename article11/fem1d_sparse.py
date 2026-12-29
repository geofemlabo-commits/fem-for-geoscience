"""1D FEM with a sparse stiffness matrix: -E u'' = f, u(0) = 0, E u'(L) = t (A = 1)."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

E, L, f, t = 1.0, 1.0, 1.0, 1.0           # (1) strong form: data of the problem

def exact(x):
    return (t * x + f * (L * x - x**2 / 2)) / E

def dexact(x):                            # du/dx of the exact solution
    return (t + f * (L - x)) / E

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

def apply_bc(K, F, p=0, ubar=0.0):        # (6) traction t, then remove the Dirichlet node p
    F = F.copy()
    F[-1] += t                            # Neumann: t v(L) goes to the last node
    u0 = np.zeros(len(F))
    u0[p] = ubar
    F -= K @ u0                           # move the known column to the right-hand side
    free = np.setdiff1d(np.arange(len(F)), [p])
    return K[free][:, free], F[free], free

def solve(ne):
    x, conn = make_mesh(ne, L)
    Kff, Ff, free = apply_bc(*assemble(x, conn))
    u = np.zeros(len(x))                  # u[0] = ubar = 0
    u[free] = spsolve(Kff, Ff)            # (7) solve the reduced system
    return x, u

XI3, W3 = np.polynomial.legendre.leggauss(3)  # 3-point rule: exact up to degree 5

def errors(x, u):                         # (8) L2 errors of u and du/dx
    e0 = e1 = 0.0
    for e in range(len(x) - 1):
        J = (x[e + 1] - x[e]) / 2.0
        for xi, w in zip(XI3, W3):
            xg = x[e] + (xi + 1.0) * J
            uh = u[e] * (1.0 - xi) / 2.0 + u[e + 1] * (1.0 + xi) / 2.0
            duh = (u[e + 1] - u[e]) / (2.0 * J)
            e0 += (uh - exact(xg))**2 * w * J
            e1 += (duh - dexact(xg))**2 * w * J
    return np.sqrt(e0), np.sqrt(e1)

def apply_bc_replace(K, F, p=0, ubar=0.0):  # diagonal replacement (article 8) on a sparse K
    F = F.copy()
    F[-1] += t
    keep = np.ones(len(F))
    keep[p] = 0.0
    F -= K @ ((1.0 - keep) * ubar)
    F[p] = ubar
    D = sp.diags_array(keep)              # zero row p and column p by D K D
    return (D @ K @ D + sp.diags_array(1.0 - keep)).tocsr(), F

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True)
    x, conn = make_mesh(3, L)
    K, F = assemble(x, conn)
    print("CSR: nnz =", K.nnz, "\n indptr  =", K.indptr, "\n indices =", K.indices,
          "\n data    =", K.data)
    Kff, Ff, free = apply_bc(K, F)
    print("reduced K =\n", Kff.toarray(), "\nreduced F =", Ff, "\nu[free] =", spsolve(Kff, Ff))
    Kr, Fr = apply_bc_replace(K, F)
    print("diagonal replacement: u =", spsolve(Kr, Fr))

    xs = np.linspace(0.0, L, 9601)        # contains every element midpoint up to 96 elements
    prev = None
    print(" ne        h     L2 error  rate   energy err  rate    max error   nodal error")
    for ne in (3, 6, 12, 24, 48, 96):
        x, u = solve(ne)
        e0, e1 = errors(x, u)
        emax = np.max(np.abs(np.interp(xs, x, u) - exact(xs)))
        enod = np.max(np.abs(u - exact(x)))
        r0, r1 = (np.log2(prev[0] / e0), np.log2(prev[1] / e1)) if prev else (np.nan, np.nan)
        print(f"{ne:3d}  {L / ne:.5f}  {e0:.4e}  {r0:5.3f}  {e1:.4e}  {r1:5.3f}  {emax:.4e}  {enod:.1e}")
        prev = (e0, e1)
