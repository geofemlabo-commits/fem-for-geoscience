"""1D transient geotherm by FEM: rho_c dT/dt = k T'' (0 < z < L, z down), T(0,t) = T_s(t), k T'(L) = 0. SI units."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import spsolve

DAY = 86400.0                             # one day [s]; every time in this code is in seconds
YEAR = 365 * DAY
L = 30.0                                  # (1) depth of the model [m]
k = 2.5                                   # thermal conductivity [W/m/K]
rho_c = 2.5e6                             # volumetric heat capacity of the ground [J/m^3/K]
H = 0.0                                   # heat production [W/m^3] (none here)
q_m = 0.0                                 # heat flow from below [W/m^2] (insulated base)
T_m, T_a = 15.0, 10.0                     # mean and amplitude of the surface temperature [deg C]
omega = 2 * np.pi / YEAR                  # angular frequency [1/s]
kappa = k / rho_c                         # thermal diffusivity [m^2/s]
delta = np.sqrt(2 * kappa / omega)        # depth where the amplitude is 1/e [m]

def T_s(t):                               # surface temperature at time t
    return T_m + T_a * np.sin(omega * t)

def exact(x, t):
    return T_m + T_a * np.exp(-x / delta) * np.sin(omega * t - x / delta)

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe):                 # (5) element conductivity Ke, mass Me and heat fe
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

def apply_bc(K, F, p=0, ubar=0.0):        # (6) basal heat flow q_m, then remove node p
    F = F.copy()
    F[-1] += q_m                          # Neumann: q_m v(L) goes to the deepest node
    u0 = np.zeros(len(F))
    u0[p] = ubar
    F -= K @ u0                           # move the known column to the right-hand side
    free = np.setdiff1d(np.arange(len(F)), [p])
    return K[free][:, free], F[free], free

def march(x, conn, T0, dt, nt, theta=1.0, T_s=T_s):   # (7) nt steps of length dt [s] from T0
    K, M, F = assemble(x, conn)
    A = M / dt + theta * K                # the same matrix in every step
    B = M / dt - (1.0 - theta) * K
    T = np.zeros((nt + 1, len(x)))        # T[n] is the temperature at time n * dt
    T[0] = T0
    for n in range(nt):
        t_new = (n + 1) * dt
        Aff, bff, free = apply_bc(A, B @ T[n] + F, ubar=T_s(t_new))
        T[n + 1, 0] = T_s(t_new)
        T[n + 1, free] = spsolve(Aff, bff)
    return np.arange(nt + 1) * dt, T

def max_error(x, t, T):                   # (8) largest nodal error at each time
    return np.abs(T - exact(x, t[:, None])).max(axis=1)

def amp_lag(t, y):                        # amplitude and lag [days] of a yearly wave fitted to y(t)
    G = np.column_stack([np.ones(len(t)), np.sin(omega * t), np.cos(omega * t)])
    _, a, b = np.linalg.lstsq(G, y, rcond=None)[0]
    return np.hypot(a, b), np.arctan2(-b, a) % (2 * np.pi) / omega / DAY

if __name__ == "__main__":
    np.set_printoptions(precision=5, suppress=True, linewidth=120)
    z = np.array([0.0, 1.0, 5.0, 10.0, 20.0, 30.0])
    print(f"delta = {delta:.4f} m, lag at delta = {1 / omega / DAY:.1f} days")
    print("z [m]          ", z)
    print("amplitude [K]  ", T_a * np.exp(-z / delta))
    print("lag [days]     ", z / delta / omega / DAY)
    q0 = k * T_a * np.sqrt(2) / delta     # amplitude of the seasonal heat flow at z = 0
    print("flux [mW/m2]   ", q0 * np.exp(-z / delta) * 1e3)

    print("\n3 elements of 1 m, surface raised from 15 to 25 deg C, backward Euler, dt = 10 days")
    x, conn = make_mesh(3, 3.0)
    K, M, F = assemble(x, conn)
    print("M/dt + K =\n", (M / (10 * DAY) + K).toarray())
    print("T =\n", march(x, conn, np.full(4, 15.0), 10 * DAY, 2, T_s=lambda t: 25.0)[1])

    print("\n60 elements, dt = 5 days, backward Euler")
    x, conn = make_mesh(60, L)
    t, T = march(x, conn, exact(x, 0.0), 5 * DAY, 73)
    i = [0, 2, 4, 6, 10, 20, 40]
    print("z =", x[i])
    for d in (90, 180, 270):
        print(f"day {d}: FEM", T[d // 5, i], "\n        exact", exact(x[i], d * DAY))
    print(f"largest error in one year: {max_error(x, t, T).max():.3f} K")

    print("\n480 elements, 360 days: largest error [K]")
    x, conn = make_mesh(480, L)
    for theta in (1.0, 0.5):
        for d in (20, 10, 5, 2.5, 1.25):
            t, T = march(x, conn, exact(x, 0.0), d * DAY, round(360 / d), theta)
            print(f"theta = {theta}, dt = {d:5.2f} days: {max_error(x, t, T).max():.4f}")

    x, conn = make_mesh(720, 45.0)        # same element size, deeper base
    t, T = march(x, conn, exact(x, 0.0), 1.25 * DAY, 288, 0.5)
    print(f"theta = 0.5, dt =  1.25 days, base at 45 m: {max_error(x, t, T).max():.4f}")

    print("\ntheta = 1/2, 2920 steps in one year: largest error [K]")
    for ne in (15, 30, 60, 120):
        x, conn = make_mesh(ne, L)
        t, T = march(x, conn, exact(x, 0.0), YEAR / 2920, 2920, 0.5)
        print(f"h = {L / ne:.2f} m: {max_error(x, t, T).max():.4f}")

    print("\nforward Euler, 60 elements, dt = 1 day")
    x, conn = make_mesh(60, L)
    print(f"limit h^2 / (6 kappa) = {(x[1] - x[0])**2 / (6 * kappa) / DAY:.4f} days")
    t, T = march(x, conn, exact(x, 0.0), DAY, 20, 0.0)
    for d in (1, 5, 8, 10, 12, 15, 20):
        print(f"day {d:2d}: largest error {max_error(x, t, T)[d]:.2g} K")
    for n in (750, 760):
        t, T = march(x, conn, exact(x, 0.0), YEAR / n, n, 0.0)
        print(f"dt = {365 / n:.3f} days: largest error in one year {max_error(x, t, T).max():.3f} K")

    x6, conn6 = make_mesh(120, 60.0)      # same element size, deeper base
    t, T = march(x6, conn6, exact(x6, 0.0), DAY, 20, 0.0)
    for d in (12, 15, 20):
        e = np.abs(T[d] - exact(x6, d * DAY))
        print(f"base at 60 m, day {d}: largest error {e.max():.2g} K at {x6[e.argmax()]:.1f} m")

    print("\nlong steps, year 3: amplitude [K] and lag [days] at 5 m and 10 m")
    for theta, n in ((1.0, 73), (1.0, 12), (0.5, 12)):
        t, T = march(x, conn, exact(x, 0.0), YEAR / n, 3 * n, theta)
        a5, l5 = amp_lag(t[-n:], T[-n:, 10])
        a10, l10 = amp_lag(t[-n:], T[-n:, 20])
        print(f"theta = {theta}, {n} steps a year: {a5:.3f}, {l5:.1f} / {a10:.3f}, {l10:.1f}")

    print("\nsurface jumps from 15 to 25 deg C, dt = 10 days: T at 0.5 m")
    for theta in (0.5, 1.0):
        print(f"theta = {theta}:", march(x, conn, np.full(len(x), 15.0), 10 * DAY, 5, theta, lambda t: 25.0)[1][1:, 1])
    print("dt = 5 s by mistake, 73 steps: surface", march(x, conn, exact(x, 0.0), 5.0, 73)[1][-1, 0])

    print("\nstart from 15 deg C everywhere: largest difference from the exact start [K]")
    T1 = march(x, conn, exact(x, 0.0), 5 * DAY, 730)[1]
    T2 = march(x, conn, np.full(len(x), T_m), 5 * DAY, 730)[1]
    for y in (1, 2, 3, 5, 10):
        dT = np.abs(T2 - T1)[73 * (y - 1) + 1:73 * y + 1].max(axis=0)
        print(f"year {y:2d}: {dT.max():.2f} at {x[dT.argmax()]:.1f} m")
