"""1D consolidation by FEM: m_v du/dt = (k_w/gamma_w) u'' (0 < z < L, z down), u(z,0) = dsigma (0 < z <= L), u(0,t) = 0 (t > 0), u'(L) = 0. SI units."""
import numpy as np
import scipy.sparse as sp
from scipy.linalg import expm
from scipy.sparse.linalg import spsolve

DAY = 86400.0                             # one day [s]; every time in this code is in seconds
YEAR = 365 * DAY
L = 5.0                                   # (1) thickness of the clay [m]
dsigma = 100.0e3                          # load placed at t = 0 [Pa]
m_v = 5.0e-7                              # compressibility of the clay skeleton [1/Pa]
k_w = 2.45e-10                            # permeability [m/s] (not the thermal conductivity)
gamma_w = 9800.0                          # unit weight of water [N/m^3]
k = k_w / gamma_w                         # takes the place of the thermal conductivity
rho_c = m_v                               # takes the place of the volumetric heat capacity
H = 0.0                                   # no source of water
q_m = 0.0                                 # no water through the base
c_v = k / rho_c                           # coefficient of consolidation [m^2/s]
s_end = m_v * dsigma * L                  # final settlement [m]
beta = (2 * np.arange(400) + 1) * np.pi / 2   # 400 terms of the series: enough for t >= 0.1 day; t = 0 is treated apart

def exact(x, t):                          # excess pore pressure u [Pa]
    if t == 0:                            # the initial condition itself; at the corner z = 0 this is a choice, as in start below
        return np.full(len(x), dsigma)
    return np.sin(np.outer(x, beta) / L) @ (2 * dsigma / beta * np.exp(-beta**2 * c_v * t / L**2))

def U_exact(Tv):                          # degree of consolidation at time factor Tv = c_v t / L^2
    Tv = np.ravel(Tv)
    return np.where(Tv == 0, 0.0, 1.0 - np.exp(-np.outer(Tv, beta**2)) @ (2 / beta**2))

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe):                 # (5) element matrices Ke, Me and vector fe
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, Me, fe = np.zeros((2, 2)), np.zeros((2, 2)), np.zeros(2)
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        Ke += k * np.outer(dN, dN) * w * J
        Me += rho_c * np.outer(N, N) * w * J
        fe += H * N * w * J
    return Ke, Me, fe

def assemble(x, conn):                    # (5) collect (row, col, value), sum on tocsr()
    rows, cols, kvals, mvals = [], [], [], []
    F = np.zeros(len(x))
    for idx in conn:
        Ke, Me, fe = element_matrices(x[idx])
        rows.append(np.repeat(idx, 2))     # [a, a, b, b]
        cols.append(np.tile(idx, 2))       # [a, b, a, b]
        kvals.append(Ke.ravel())
        mvals.append(Me.ravel())
        F[idx] += fe
    n = len(x)
    ij = (np.concatenate(rows), np.concatenate(cols))
    K = sp.coo_array((np.concatenate(kvals), ij), shape=(n, n)).tocsr()
    M = sp.coo_array((np.concatenate(mvals), ij), shape=(n, n)).tocsr()
    return K, M, F

def apply_bc(K, F, p=0, ubar=0.0):        # (6) flow q_m through the base, then remove node p
    F = F.copy()
    F[-1] += q_m                          # Neumann: q_m v(L) goes to the deepest node
    u0 = np.zeros(len(F))
    u0[p] = ubar
    F -= K @ u0                           # move the known column to the right-hand side
    free = np.setdiff1d(np.arange(len(F)), [p])
    return K[free][:, free], F[free], free

def march(x, conn, u0, dt, nt, theta=1.0):   # (7) nt steps of length dt [s] from u0
    K, M, F = assemble(x, conn)
    A = M / dt + theta * K                # the same matrix in every step
    B = M / dt - (1.0 - theta) * K
    u = np.zeros((nt + 1, len(x)))        # u[n] is the pressure at time n * dt; u[n, 0] = 0 for n > 0
    water = np.zeros(nt + 1)              # water that has left through the top [m^3 per m^2]
    u[0] = u0
    for n in range(nt):
        b = B @ u[n] + F
        Aff, bff, free = apply_bc(A, b)
        u[n + 1, free] = spsolve(Aff, bff)
        water[n + 1] = water[n] - dt * (A @ u[n + 1] - b)[0]   # reaction of node 0
    return np.arange(nt + 1) * dt, u, water

def march_be_start(x, conn, u0, dt, nt, m=4, r=0.5):   # m backward Euler steps of length r * dt, then theta = 1/2
    skip = round(m * r)                   # full steps replaced; m * r must be a whole number, or the end time shifts
    if not isinstance(m, (int, np.integer)) or m < 1 or r <= 0 or abs(m * r - skip) > 1e-9 or not 1 <= skip <= nt:
        raise ValueError("a positive integer m, r > 0 and a whole number m * r <= nt are required")
    t1, u1, w1 = march(x, conn, u0, r * dt, m)
    t2, u2, w2 = march(x, conn, u1[-1], dt, nt - skip, theta=0.5)
    return np.r_[t1, t1[-1] + t2[1:]], np.vstack([u1, u2[1:]]), np.r_[w1, w1[-1] + w2[1:]]

def semidiscrete(x, conn, u0, t):         # exact in time on the given mesh: M_ff du_f/dt + K_ff u_f = 0 for t > 0
    K, M, _ = assemble(x, conn)
    K, M = K.toarray(), M.toarray()
    v0 = np.linalg.solve(M[1:, 1:], M[1:] @ u0)   # limit of the first backward Euler step as dt -> 0
    return np.r_[0.0, expm(-np.linalg.solve(M[1:, 1:], K[1:, 1:]) * t) @ v0]

def settlement(x, u):                     # (8) integral of m_v (dsigma - u); exact for linear elements
    return np.trapezoid(m_v * (dsigma - u), x, axis=-1)   # np.trapz in NumPy 1.x

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=120)
    Tv = lambda years: c_v * np.asarray(years) * YEAR / L**2
    s_exact = lambda years: s_end * U_exact(Tv(years)) * 100     # [cm]
    print(f"c_v = {c_v:.4g} m^2/s = {c_v * YEAR:.4f} m^2/year, L^2/c_v = {L**2 / c_v / YEAR:.2f} years, final settlement {s_end * 100:.3f} cm")
    T = np.linspace(0.1, 1.0, 9001)
    for U in (0.5, 0.9):                  # find Tv by interpolation in the exact curve
        T_U = np.interp(U, U_exact(T), T)
        years = T_U * L**2 / c_v / YEAR
        print(f"U = {U:.0%}: Tv = {T_U:.5f}, {years:.3f} years (drained at the top), {years / 4:.3f} years (top and bottom)")

    T = np.linspace(1.0, 3.0, 9001)
    left = s_end * 1000 * (1 - U_exact(T))                       # settlement still to come [mm]
    for mm in (10, 1):
        print(f"{mm} mm left after {np.interp(-mm, -left, T) * L**2 / c_v / YEAR:.1f} years")
    print(f"left after 30 years: {(s_end * 100 - s_exact(30)[0]) * 10:.2f} mm")

    print("\n(A) 20 elements, dt = 0.1 year, backward Euler")
    x, conn = make_mesh(20, L)
    start = np.full(len(x), dsigma)       # the top node too, so that s(0) = 0; the first step sets it to 0
    t, u, water = march(x, conn, start, 0.1 * YEAR, 300)
    s = settlement(x, u)
    ys = np.array([0.1, 1, 3, 10, 30])
    print("years      =", ys, "\nFEM s [cm] =", s[np.rint(ys * 10).astype(int)] * 100, "\nexact      =", s_exact(ys))
    print(f"water out - settlement: at most {np.abs(water - s).max():.1e} m")
    for y in (1, 10):
        q_exact = k * 2 * dsigma / L * np.exp(-beta**2 * Tv(y)).sum()
        mean = (s_exact(y) - s_exact(y - 0.1))[0] / 0.1
        print(f"outflow [cm/year], mean over the 0.1 year up to year {y}: reaction {(water[10 * y] - water[10 * y - 1]) / 0.1 * 100:.3f}, exact {mean:.3f}; at the instant of year {y}: exact {q_exact * YEAR * 100:.3f}")
    wrong = np.where(x == 0, 0.0, start)
    _, uw, ww = march(x, conn, wrong, 0.1 * YEAR, 300)
    sw = settlement(x, uw)
    print(f"top node 0 from the start: s(0) = {sw[0] * 100:.3f} cm, (s - s(0)) - water: at most {np.abs(sw - sw[0] - ww).max():.1e} m")

    runs = (("backward Euler      ", lambda x, conn, u0, dt, n: march(x, conn, u0, dt, n)),
            ("theta = 1/2         ", lambda x, conn, u0, dt, n: march(x, conn, u0, dt, n, 0.5)),
            ("1 full BE step first", lambda x, conn, u0, dt, n: march_be_start(x, conn, u0, dt, n, 1, 1.0)),
            ("4 half BE steps     ", lambda x, conn, u0, dt, n: march_be_start(x, conn, u0, dt, n)))
    print("\n(B) dt = 1 year, 20 elements: u [kPa] at 0.25 m, years 1 to 5")
    print("exact               ", np.array([exact([0.25], y * YEAR)[0] for y in range(1, 6)]) / 1e3)
    for name, run in runs:
        t, u, _ = run(x, conn, start, YEAR, 5)
        print(name, u[[np.abs(t - y * YEAR).argmin() for y in range(1, 6)], 1] / 1e3)
    a = 12 * c_v * YEAR / x[1]**2
    print(f"a = {a:.1f}: one step multiplies the finest component by {1 / (1 + a):.4f} (theta = 1), {(1 - a / 2) / (1 + a / 2):.4f} (theta = 1/2)")

    print("\n(C) 160 elements, dt = 1, 0.5, 0.25 years: exact s - FEM s [cm]; FEM u - exact u at 0.25 m [kPa]")
    xf, connf = make_mesh(160, L)
    startf = np.full(len(xf), dsigma)
    for y in (3, 10):
        rate = k * 2 * dsigma / L * np.exp(-beta**2 * Tv(y)).sum() * YEAR * 100
        print(f"year {y:2d}, exact rate {rate:.4f} cm/year; rate * dt/2 =", rate * np.array([1, 0.5, 0.25]) / 2)
        for name, run in runs:
            ends = [run(xf, connf, startf, dt * YEAR, round(y / dt))[1][-1] for dt in (1, 0.5, 0.25)]
            print(f"  {name}", np.array([s_exact(y)[0] - settlement(xf, e) * 100 for e in ends]),
                  np.array([(e[8] - exact([0.25], y * YEAR)[0]) / 1e3 for e in ends]))

    print(f"\n(D) short steps, backward Euler: h^2 / (6 c_v) = {x[1]**2 / (6 * c_v) / DAY:.3f} days for 20 elements")
    for d in (0.1, 1, 2, 2.5):
        print(f"first step of {d} days: u at 0.25 m = {march(x, conn, start, d * DAY, 1)[1][1, 1] / 1e3:.1f} kPa")
    print(f"after 2.5 days, exact: {exact([0.25], 2.5 * DAY)[0] / 1e3:.1f} kPa")
    for ne, n in ((20, 1), (20, 25), (200, 25)):
        xs, conns = make_mesh(ne, L)
        u = march(xs, conns, np.full(ne + 1, dsigma), 2.5 * DAY / n, n)[1] / 1e3
        print(f"  {ne} elements, {n} steps: {u[-1, ne // 20]:.1f} kPa, largest pressure on the way {u.max():.1f} kPa")
    ex = exact([0.25], 10 * DAY)[0] / 1e3
    print(f"after 10 days, 20 elements, exact: {ex:.4f} kPa")
    for d in (1, 0.5, 0.25, 0.125):
        t, u, _ = march(x, conn, start, d * DAY, round(10 / d))
        print(f"  dt = {d} days, {len(t) - 1} steps to day {t[-1] / DAY:g}: {u[-1, 1] / 1e3:.4f} kPa, error {abs(u[-1, 1] / 1e3 - ex):.4f} kPa")
    print(f"  dt -> 0 on the same mesh: {semidiscrete(x, conn, start, 10 * DAY)[1] / 1e3:.4f} kPa")
    t, u, _ = march_be_start(x, conn, start, 3 * DAY, 2)
    print(f"4 half BE steps, dt = 3 days: {u[1, 1] / 1e3:.2f} kPa after the first step ({t[1] / DAY:g} days)")
    xn = np.insert(x, 1, 0.025)           # only the top element is divided, into 0.025 m and 0.225 m
    u = march(xn, np.array([[e, e + 1] for e in range(21)]), np.full(22, dsigma), 0.1 * DAY, 1)[1][1] / 1e3
    print(f"uneven mesh, first step of 0.1 days: u = {u[1:5]} kPa at z = {xn[1:5]} m")
    h = np.diff(xn)
    print(f"  h^2 / (6 c_v) = {h[0]**2 / (6 * c_v) / DAY:.3f} days for the top element, {h.max()**2 / (6 * c_v) / DAY:.3f} days for the longest one")
