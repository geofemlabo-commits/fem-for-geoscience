"""One 4-node quadrilateral element for 2D steady heat conduction: -div(k grad T) = H. SI units."""
import numpy as np

XI = np.array([-1.0, 1.0]) / np.sqrt(3.0)  # 2-point Gauss-Legendre points
W = np.array([1.0, 1.0])                   # and weights on [-1, 1]

def element_matrices_1d(xe, k, H):        # article 13: 2-node line element
    J = (xe[1] - xe[0]) / 2.0              # dx/dxi = h_e / 2
    Ke, fe = np.zeros((2, 2)), np.zeros(2)
    for xi, w in zip(XI, W):
        N = np.array([(1.0 - xi) / 2.0, (1.0 + xi) / 2.0])  # shape functions
        dN = np.array([-0.5, 0.5]) / J                      # dN/dx = (dN/dxi) / J
        Ke += k * np.outer(dN, dN) * w * J
        fe += H * N * w * J
    return Ke, fe

def shape(xi, eta):                       # 4 shape functions and their derivatives
    N = np.array([(1 - xi) * (1 - eta), (1 + xi) * (1 - eta),
                  (1 + xi) * (1 + eta), (1 - xi) * (1 + eta)]) / 4.0
    dN = np.array([[-(1 - eta), 1 - eta, 1 + eta, -(1 + eta)],         # dN/dxi
                   [-(1 - xi), -(1 + xi), 1 + xi, 1 - xi]]) / 4.0      # dN/deta
    return N, dN

def check_element(xe):                    # det J > 0 at the 4 corners means det J > 0 everywhere
    for xi, eta in ((-1, -1), (1, -1), (1, 1), (-1, 1)):
        if np.linalg.det(shape(xi, eta)[1] @ xe) <= 0:
            raise ValueError("det J <= 0 at a corner: check the node order and the shape")

def element_matrices(xe, k, H):           # xe: 4 x 2 node coordinates that passed check_element
    Ke, fe = np.zeros((4, 4)), np.zeros(4)
    for xi, wx in zip(XI, W):
        for eta, wy in zip(XI, W):
            N, dN = shape(xi, eta)
            J = dN @ xe                    # 2 x 2 Jacobian matrix
            B = np.linalg.solve(J, dN)     # rows: dN/dx, dN/dy
            dA = np.linalg.det(J) * wx * wy
            Ke += k * B.T @ B * dA
            fe += H * N * dA
    return Ke, fe

SQUARE = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0]])
RECT = np.array([[0.0, 0.0], [2.0, 0.0], [2.0, 1.0], [0.0, 1.0]])
TRAPEZOID = np.array([[0.0, 0.0], [2.0, 0.0], [1.5, 1.0], [0.5, 1.0]])
CONCAVE = np.array([[0.0, 0.0], [1.0, 0.0], [0.4, 0.4], [0.0, 1.0]])
K11_TRAPEZOID = 13 * np.log(2) / 12 - 1 / 8   # exact Ke[0,0] of the trapezoid, k = 1

def with_gauss(n, xe, k=1.0):             # Ke with n x n Gauss points
    global XI, W
    saved = XI, W
    XI, W = np.polynomial.legendre.leggauss(n)
    Ke = element_matrices(xe, k, 0.0)[0]
    XI, W = saved
    return Ke

def rectangle_from_1d(a, b, k):           # the same Ke from products of 1D matrices
    stiff = lambda h: np.array([[1.0, -1.0], [-1.0, 1.0]]) / h
    mass = lambda h: np.array([[2.0, 1.0], [1.0, 2.0]]) * h / 6.0
    Ke = k * (np.kron(mass(b), stiff(a)) + np.kron(stiff(b), mass(a)))
    order = [0, 1, 3, 2]                   # counterclockwise node order
    return Ke[np.ix_(order, order)]

if __name__ == "__main__":
    np.set_printoptions(precision=6, suppress=True)
    Ke, fe = element_matrices_1d(np.array([0.0, 1.0]), 1.0, 1.0)
    print("1D element, h = 1:  Ke =", Ke.tolist(), " fe =", fe)
    Ke, fe = element_matrices(SQUARE, 1.0, 1.0)
    print("unit square: 6 Ke =\n", 6 * Ke, "\n fe =", fe)
    print(" row sums =", np.abs(Ke.sum(axis=1)).max().round(12), " eigenvalues =", np.abs(np.linalg.eigvalsh(Ke)))
    print(" difference from the 1D products:", f"{np.abs(Ke - rectangle_from_1d(1, 1, 1)).max():.1e}")
    Ke, _ = element_matrices(RECT, 1.0, 0.0)
    print("rectangle 2 x 1: 12 Ke =\n", 12 * Ke)
    print(" difference from the 1D products:", f"{np.abs(Ke - rectangle_from_1d(2, 1, 1)).max():.1e}")
    Ke, _ = element_matrices(TRAPEZOID, 1.0, 0.0)
    print("trapezoid: Ke =\n", Ke, "\n row sums =", np.abs(Ke.sum(axis=1)).max().round(12))
    for eta, name in ((-1, "bottom"), (0, "middle"), (1, "top")):
        J = shape(0.0, eta)[1] @ TRAPEZOID
        print(f" {name:6s} (xi = 0): J = {J.tolist()}, det J = {np.linalg.det(J):.3f}")
    for n in (2, 3, 4, 10):
        K11 = with_gauss(n, TRAPEZOID)[0, 0]
        print(f" {n:2d} x {n:<2d} Gauss points: Ke[0,0] = {K11:.6f}, relative error = {abs(K11 / K11_TRAPEZOID - 1):.2e}")
    for name, xe in (("square", SQUARE), ("rectangle", RECT), ("trapezoid", TRAPEZOID),
                     ("clockwise square", SQUARE[::-1]), ("concave", CONCAVE)):
        gauss = min(np.linalg.det(shape(a, b)[1] @ xe) for a in XI for b in XI)
        try:
            check_element(xe)
            result = "passed"
        except ValueError as err:
            result = f"rejected ({err})"
        print(f"{name}: smallest det J at the Gauss points = {gauss:.8f}, check_element: {result}")
