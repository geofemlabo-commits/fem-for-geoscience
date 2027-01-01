"""1D shear waves in a soft layer by FEM: rho u_tt = (G u')' (0 < z < L, z down), G u'(0) = 0, G u'(L) = Z_b (2 vel_in - u_t). SI units."""
import numpy as np
import scipy.sparse as sp
from scipy.sparse.linalg import splu

L = 30.0                                  # (1) thickness of the soft layer [m]
rho, V_s = 1600.0, 150.0                  # density [kg/m^3] and S-wave speed [m/s] of the layer
G = rho * V_s**2                          # shear modulus [Pa]
rho_b, V_b = 2000.0, 600.0                # bedrock
Z_s, Z_b = rho * V_s, rho_b * V_b         # impedances [kg/m^2/s]
u_0, T_p = 0.5e-3, 0.3                    # height [m] and length [s] of the incoming wave
t_L = L / V_s                             # one-way travel time [s]
trans = 2 * Z_b / (Z_s + Z_b)             # transmitted part at the base
refl = (Z_s - Z_b) / (Z_s + Z_b)          # part reflected back into the layer

def u_in(t):                              # displacement of the incoming wave (used only by exact)
    return np.where((t > 0) & (t < T_p), u_0 * np.sin(np.pi * t / T_p)**4, 0.0)

def vel_in(t):                            # its velocity: this is what march needs
    a = np.pi * t / T_p
    return np.where((t > 0) & (t < T_p), 4 * u_0 * np.pi / T_p * np.sin(a)**3 * np.cos(a), 0.0)

def exact(x, t, u_in=u_in, trans=trans, refl=refl):   # sum of the reflections
    u = 0.0
    for n in range(int(np.max(t) / (2 * t_L)) + 2):
        t_n = t - (2 * n + 1) * t_L
        u = u + refl**n * (u_in(t_n + x / V_s) + u_in(t_n - x / V_s))
    return trans * u

def make_mesh(ne, L):                     # (4) mesh: nodes and ne x 2 connectivity
    x = np.linspace(0.0, L, ne + 1)
    conn = np.array([[e, e + 1] for e in range(ne)])
    return x, conn

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices(xe):                 # (5) element stiffness Ke and mass Me
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, Me = np.zeros((2, 2)), np.zeros((2, 2))
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        Ke += G * np.outer(dN, dN) * w * J
        Me += rho * np.outer(N, N) * w * J
    return Ke, Me

def assemble(x, conn):                    # (5) collect (row, col, value), sum on tocsr()
    rows, cols, kvals, mvals = [], [], [], []
    for idx in conn:
        Ke, Me = element_matrices(x[idx])
        rows.append(np.repeat(idx, 2))     # [a, a, b, b]
        cols.append(np.tile(idx, 2))       # [a, b, a, b]
        kvals.append(Ke.ravel())
        mvals.append(Me.ravel())
    n = len(x)
    ij = (np.concatenate(rows), np.concatenate(cols))
    K = sp.coo_array((np.concatenate(kvals), ij), shape=(n, n)).tocsr()
    M = sp.coo_array((np.concatenate(mvals), ij), shape=(n, n)).tocsr()
    return K, M

def base_matrix(n, Z_b=Z_b):              # (6) C: only the base node, where waves leave the layer
    return sp.coo_array(([Z_b], ([n - 1], [n - 1])), shape=(n, n)).tocsr()

def march(x, conn, dt, nt, theta=0.5, vel_in=vel_in, Z_b=Z_b):   # (7) nt steps of length dt [s] from rest
    K, M = assemble(x, conn)
    C = base_matrix(len(x), Z_b)
    A = M / dt + theta * C + theta**2 * dt * K               # the same matrix in every step
    B = M / dt - (1 - theta) * C - theta * (1 - theta) * dt * K
    solve = splu(A.tocsc()).solve                            # factorize once, reuse in every step
    t = np.arange(nt + 1) * dt
    F = np.zeros((nt + 1, len(x)))
    F[:, -1] = 2 * Z_b * vel_in(t)                           # push of the incoming wave at the base
    u, vel = np.zeros((nt + 1, len(x))), np.zeros((nt + 1, len(x)))
    for n in range(nt):
        vel[n + 1] = solve(B @ vel[n] - K @ u[n] + theta * F[n + 1] + (1 - theta) * F[n])
        u[n + 1] = u[n] + dt * (theta * vel[n + 1] + (1 - theta) * vel[n])
    return t, u, vel

def max_error(x, t, u, u_in=u_in, Z_b=Z_b):   # (8) largest nodal error at each time; same Z_b as march
    ref = exact(x, t[:, None], u_in, trans=2 * Z_b / (Z_s + Z_b), refl=(Z_s - Z_b) / (Z_s + Z_b))
    return np.abs(u - ref).max(axis=1)

def energy(x, conn, u, vel):              # (9) kinetic + elastic energy in the layer [J/m^2]
    K, M = assemble(x, conn)
    return ((vel @ M) * vel + (u @ K) * u).sum(axis=1) / 2

def base_work(t, vel, theta=0.5, vel_in=vel_in, Z_b=Z_b):   # (9) work done on the layer through the base [J/m^2]; same vel_in and Z_b as march
    dt = t[1] - t[0]
    v = theta * vel[1:, -1] + (1 - theta) * vel[:-1, -1]
    f = 2 * Z_b * (theta * vel_in(t[1:]) + (1 - theta) * vel_in(t[:-1])) - Z_b * v
    return np.r_[0.0, np.cumsum(dt * f * v)]

def amplification(f, Z_b=Z_b):            # (10) surface amplitude / amplitude on outcropping bedrock
    a = 2 * np.pi * f * t_L
    return 1 / np.sqrt(np.cos(a)**2 + (Z_s / Z_b)**2 * np.sin(a)**2)

def sine_in(f):                           # (10) incoming sine wave of frequency f [Hz]: displacement (exact) and velocity (march)
    w = 2 * np.pi * f
    return lambda t: np.where(t > 0, u_0 * np.sin(w * t), 0.0), lambda t: u_0 * w * np.cos(w * t)

def shake(x, conn, f, dt=0.005, nt=2400, Z_b=Z_b):   # (10) keep shaking the base with this sine wave
    return march(x, conn, dt, nt, vel_in=sine_in(f)[1], Z_b=Z_b)

def amplitude(t, y, f, t_from=8.0):       # amplitude of a sine wave of frequency f fitted to y(t), t >= t_from
    late = t > t_from - 1e-9
    w = 2 * np.pi * f
    X = np.column_stack([np.ones(late.sum()), np.sin(w * t[late]), np.cos(w * t[late])])
    _, a, b = np.linalg.lstsq(X, y[late], rcond=None)[0]
    return np.hypot(a, b)

if __name__ == "__main__":
    np.set_printoptions(precision=4, suppress=True, linewidth=130)
    mm = 1e3
    peaks = 0.35 + 0.4 * np.arange(6)
    at = lambda t, times: np.rint(np.asarray(times) / t[1]).astype(int)   # step numbers of given times
    print(f"Z_s/Z_b = {Z_s / Z_b:.3f}, transmitted {trans:.4f}, reflected {refl:.4f}, natural period {4 * t_L:.2f} s")
    print("exact surface peaks [mm]", exact(0.0, peaks) * mm)
    Ke, Me = element_matrices(np.array([0.0, 1.0]))
    print("h = 1 m: Ke / 3.6e7 =", (Ke / 3.6e7).tolist(), " Me =", Me.round(2).tolist(), f" sum of Me = {Me.sum():.0f}")
    x, conn = make_mesh(3, L)
    K, M = assemble(x, conn)
    A = (M / 0.005 + base_matrix(4) / 2 + 0.005 * K / 4).toarray()
    print("3 elements, dt = 5 ms, A =\n", A.round(1))

    print("\n30 elements, dt = 5 ms, theta = 1/2: u [mm] at z = 0, 10, 20, 30 m")
    x, conn = make_mesh(30, L)
    t, u, vel = march(x, conn, 0.005, 600)
    for s in (0.2, 0.35, 0.5, 0.75):
        print(f"t = {s:.2f} s: FEM", u[at(t, s), ::10] * mm, " exact", exact(x[::10], s) * mm)
    print("FEM surface peaks [mm]  ", u[at(t, peaks), 0] * mm)
    print(f"largest error in 3 s: {max_error(x, t, u).max() * mm:.4f} mm")
    E, work = energy(x, conn, u, vel), base_work(t, vel)
    s = np.linspace(0.0, T_p, 30001)
    print(f"energy of the incoming wave {(Z_b * vel_in(s)**2).sum() * s[1]:.3f} J/m^2, left in the layer at 0.3, 0.7, 1.1 s:", E[at(t, [0.3, 0.7, 1.1])])
    print(f"work at the base minus energy in the layer: at most {np.abs(work - E).max() / E.max():.1e} of the maximum")

    print("\nhalve h and dt together: largest error in 1.2 s [mm]")
    for ne, dt in ((15, 0.01), (30, 0.005), (60, 0.0025), (120, 0.00125)):
        xm, cm = make_mesh(ne, L)
        print(f"{ne:4d} elements, dt = {dt * 1e3:5.2f} ms: {max_error(xm, *march(xm, cm, dt, round(1.2 / dt))[:2]).max() * mm:.5f}")
    print("dt = 0.5 ms, element size only: largest error at the surface in 1.2 s [mm]")
    for ne in (3, 6, 10, 15, 30):
        xm, cm = make_mesh(ne, L)
        tm, um, _ = march(xm, cm, 0.0005, 2400)
        print(f"{ne:4d} elements: {np.abs(um[:, 0] - exact(0.0, tm)).max() * mm:.3f}")
    print("30 elements, dt only: largest error in 1.2 s [mm], dt = 10, 5, 2.5, 1.25 ms")
    for theta in (0.5, 1.0):
        print(f"theta = {theta}:", np.array([max_error(x, *march(x, conn, dt, round(1.2 / dt), theta)[:2]).max() * mm
                                            for dt in (0.01, 0.005, 0.0025, 0.00125)]))

    print("\nbackward Euler, 30 elements: surface [mm] at", peaks[:5], "s")
    for dt in (0.01, 0.005, 0.00125):
        tb, ub, _ = march(x, conn, dt, round(2.4 / dt), 1.0)
        print(f"dt = {dt * 1e3:5.2f} ms:", ub[at(tb, peaks[:5]), 0] * mm)
    print("forward Euler, 30 elements: largest displacement [m]")
    for dt, times in ((0.005, (0.04, 0.05)), (0.001, (0.05, 0.06))):
        tf, uf, _ = march(x, conn, dt, round(0.06 / dt), 0.0)
        print(f"dt = {dt * 1e3:.0f} ms:", ", ".join(f"{np.abs(uf[at(tf, s)]).max():.2g} at {s} s" for s in times), f"(node at z = {x[np.abs(uf[-1]).argmax()]:.0f} m)")
    for dt in (0.01, 0.005):
        a, n = 2 * np.pi / 0.8 * dt, round(0.8 / dt)
        print(f"spring of period 0.8 s, dt = {dt * 1e3:.0f} ms, one period: backward {(1 + a**2)**(-n / 2):.3f}, forward {(1 + a**2)**(n / 2):.3f} times")

    print("\nshaking without end: surface / outcropping bedrock")
    for f in (0.5, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0, 3.75):
        ts, us, _ = shake(x, conn, f)
        print(f"f = {f:4.2f} Hz: FEM {amplitude(ts, us[:, 0], f) / (2 * u_0):.3f}, exact {amplification(f):.3f}")
    sine, sine_vel = sine_in(1.25)
    ts, us, vs = shake(x, conn, 1.25, nt=600)
    s = 0.4 * np.arange(1, 8)
    print("f = 1.25 Hz, surface [mm] every 0.4 s: exact", exact(0.0, s, sine) * mm, "\n                                       FEM  ", us[at(ts, s), 0] * mm)
    print(f"largest error in 3 s: {max_error(x, ts, us, sine).max() * mm:.3f} mm")
    E, work = energy(x, conn, us, vs), base_work(ts, vs, vel_in=sine_vel)
    print(f"at 3 s: work at the base {work[-1]:.3f}, energy in the layer {E[-1]:.3f} J/m^2; they differ by at most {np.abs(work - E).max() / E.max():.1e} of the maximum")

    print("\nother bases: surface [mm]")
    print("motion of the base prescribed, single wave", exact(0.0, peaks[:4], trans=1.0, refl=-1.0) * mm)
    print("motion of the base prescribed, 1.25 Hz    ", exact(0.0, s[:4], sine, trans=1.0, refl=-1.0) * mm)
    t1, u1, _ = march(x, conn, 0.005, 480, Z_b=Z_s)
    print(f"matched impedances (Z_b = Z_s): peak {u1[:, 0].max() * mm:.4f}, after 0.55 s at most {np.abs(u1[110:, 0]).max() * mm:.4f}, largest error {max_error(x, t1, u1, Z_b=Z_s).max() * mm:.4f}")
