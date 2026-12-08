"""
MATH 3651 Final Project -- Question 3
Propulsion speed U from the force-free condition

    int_0^{2pi} int_0^{pi} Sigma_z sin(theta) dtheta dphi = 0

Nothing depends on phi (d/dphi = 0), so the phi integral is just a factor of 2*pi:

    2*pi * int_0^{pi} Sigma_z(r=1, theta) sin(theta) dtheta = 0

That leaves a 1D quadrature in theta at r = 1. Sigma_z needs:
  * C1..D3 for a given U        -> linear system from Question 1
  * dv/dr, dv/dtheta at r = 1   -> Question 2's five-point forward difference, h = 3.86522e-4
  * the pressure p              -> formula given in the assignment

Then a root-finding method solves F(U) = 0.

Methods used (lecture slides):
  * Composite Simpson's rule ........ week 9 (Algorithm: Composite Simpson's Rule)
  * Gauss-Legendre quadrature ....... week 10 (node/weight table, change of variables to [a, b])
  * Gaussian elimination ............ week 11 (same direct method as Question 1)
  * Bisection ....................... BisectionAlgo.py from class; secant added for comparison

Analytical check (Question 4): int_0^pi Sigma_z sin(theta) dtheta = 2 - 3U, so U = 2/3 for any alpha, beta.
"""

import math
import time

PI = math.pi

# =============================================================================
# 1. COEFFICIENTS (Question 1)
# =============================================================================
# Same 6x6 block-diagonal system as Question 1.py, written as a function of
# U, alpha, beta so the root-finder (and Question 5) can change them.
# The solver itself is the teammate's gaussian_elimination from Question 1.py.
# Columns: [C1, D1, C2, D2, C3, D3]. Rows are the r = 1 boundary conditions
# with the theta factors cancelled, as in equations_with_cancellation().

def build_system(U, alpha=1.0, beta=1.0):
    A = [
        [1.0,    1.0,    0.0,   0.0,   0.0,      0.0],      # v1 radial:      C1 + D1 = U
        [-0.5,   0.5,    0.0,   0.0,   0.0,      0.0],      # v1 tangential: -C1/2 + D1/2 = 1 - U
        [0.0,    0.0,    0.25,  0.25,  0.0,      0.0],      # v2 radial:     (C2 + D2)/4 = 0
        [0.0,    0.0,    0.0,   0.5,   0.0,      0.0],      # v2 tangential:  D2/2 = alpha/2
        [0.0,    0.0,    0.0,   0.0,   0.25,     0.25],     # v3 radial:     (C3 + D3)/4 = 0
        [0.0,    0.0,    0.0,   0.0,   1.0/16,   3.0/16],   # v3 tangential: (C3 + 3 D3)/16 = beta/8
    ]
    b = [U, 1.0 - U, 0.0, alpha / 2.0, 0.0, beta / 8.0]
    return A, b


# Copied from Question 1.py (teammate's Gaussian elimination, week 11 algorithm)
def gaussian_elimination(A, b, n, tolerance):  # Direct method
    A = [row[:] for row in A]  # Preserve original matrix [:] slices to creates a copy of each individual row
    b = b[:] #preserves b as specified above with A (no need for a loop since its just one column)
    for i in range(n-1): #goes through each column except for the last one
        p = i #initially looks at diagnol entry
        while p < n and abs(A[p][i]) < tolerance: #arbitrary tolerance just for now allows us to treat an entry as 0, along
            p += 1 #moves down one row in same column looking for a non-zero pivot (based on tolerance)
        if p == n:
            print("No unique Solution")
            return
        if p != i: #switches the rows if diangol entry isn't usable for pivoting
            A[i], A[p] = A[p], A[i] #row swap on A
            b[i], b[p] = b[p], b[i] #row swap on B
        for j in range(i+1, n): #goes through all the rows below the pivot
            factor = A[j][i] / A[i][i] #denoted m when we do it analytically, just shows multiplicative factor
            for k in range(i, n): #starts at i, ends a n-1, goes though all columns starting at pivot column
                A[j][k] = A[j][k] - factor*A[i][k] #does the row operation
            b[j] = b[j] - factor*b[i] #same as above but to b
    if abs(A[n-1][n-1]) < tolerance: #makes sure that diagnol entry is less than our tolerance (ie: bassically zero)
        print("No unique Solution")  # this is the case where p>n on slides
        return
    x = [0.0 for i in range(n)] #gives us the intial x in the Ax=b equation
    x[n-1] = b[n-1] / A[n-1][n-1] #solves for the last unknown
    for i in range(n-2, -1, -1): #moves upward
        total = 0 #initializes each row solution
        for j in range(i+1, n): #goes through each of the previous unknowns to plug in
            total += A[i][j] * x[j] #goes through product of coefficients and x values
        x[i] = (b[i] - total) / A[i][i] #solves the current unknown
    return x #completed vector solution


def get_coefficients(U, alpha=1.0, beta=1.0):
    """Returns [C1, D1, C2, D2, C3, D3] for a given U."""
    A, b = build_system(U, alpha, beta)
    return gaussian_elimination(A, b, 6, 1e-5)


# =============================================================================
# 2. VELOCITY FIELD AND PRESSURE (given in the assignment)
# =============================================================================

def v_r(r, th, c):
    C1, D1, C2, D2, C3, D3 = c
    return ((C1 / r + D1 / r**3) * math.cos(th)
            + 0.25 * (C2 / r**2 + D2 / r**4) * (1 + 3 * math.cos(2 * th))
            + 0.25 * (C3 / r**3 + D3 / r**5) * math.cos(th) * (-1 + 5 * math.cos(2 * th)))


def v_theta(r, th, c):
    C1, D1, C2, D2, C3, D3 = c
    return ((-0.5 * C1 / r + 0.5 * D1 / r**3) * math.sin(th)
            + 0.5 * (D2 / r**4) * math.sin(2 * th)
            + (1.0 / 16) * (C3 / r**3 + 3 * D3 / r**5) * math.sin(th) * (3 + 5 * math.cos(2 * th)))


def pressure(r, th, c):
    "Equation for pressure p = (C1/R^2)cos(theta)+(C2/2r^3)[1+3cos(2theta)] +(5C3/16r^4)[3cos(theta)+5cos(3theta)]"
    C1, D1, C2, D2, C3, D3 = c
    return (C1 / r**2 * math.cos(th)
            + C2 / (2 * r**3) * (1 + 3 * math.cos(2 * th))
            + 5 * C3 / (16 * r**4) * (3 * math.cos(th) + 5 * math.cos(3 * th)))


# =============================================================================
# 3. NUMERICAL DERIVATIVES (Question 2)
# =============================================================================
# Custom five-point FORWARD difference from the Question 2 section of the report:
#   f'(x) ~ [-115 f(x) + 192 f(x+h/2) - 90 f(x+h) + 15 f(x+2h) - 2 f(x+3h)] / (30h)
# Fourth-order accurate (error O(h^4)). Forward steps keep every evaluation
# point at r >= 1, so nothing is evaluated inside the microorganism.
# H_OPT is the optimal step size the Question 2 analysis found.

H_OPT = 3.86522e-4
H_R = H_OPT       # step for d/dr
H_THETA = H_OPT   # step for d/dtheta


def five_point_forward(g, x, h):
    """Five-point forward difference for a single-variable function g (Question 2b)."""
    return (-115 * g(x) + 192 * g(x + h / 2) - 90 * g(x + h)
            + 15 * g(x + 2 * h) - 2 * g(x + 3 * h)) / (30 * h)


def d_dr(f, r, th, c, h=None):
    """Partial derivative in r: hold theta fixed, vary r."""
    h = H_R if h is None else h
    return five_point_forward(lambda rr: f(rr, th, c), r, h)


def d_dtheta(f, r, th, c, h=None):
    """Partial derivative in theta: hold r fixed, vary theta."""
    h = H_THETA if h is None else h
    return five_point_forward(lambda tt: f(r, tt, c), th, h)


# =============================================================================
# 4. STRESSES AND THE INTEGRAND
# =============================================================================

def sigma_rr(r, th, c):
    """Eq. (3): sigma_rr = -p + 2 dv_r/dr"""
    return -pressure(r, th, c) + 2 * d_dr(v_r, r, th, c)


def sigma_thetar(r, th, c):
    """Eq. (4): sigma_thetar = dv_theta/dr - v_theta/r + (1/r) dv_r/dtheta"""
    return d_dr(v_theta, r, th, c) - v_theta(r, th, c) / r + d_dtheta(v_r, r, th, c) / r


def Sigma_z(r, th, c):
    """Force in the swimming (z) direction."""
    return sigma_rr(r, th, c) * math.cos(th) - sigma_thetar(r, th, c) * math.sin(th)


def make_integrand(c, r=1.0):
    """Returns g(theta) = Sigma_z(1, theta) * sin(theta) for fixed coefficients."""
    return lambda th: Sigma_z(r, th, c) * math.sin(th)


# =============================================================================
# 5. QUADRATURE
# =============================================================================

def composite_simpson(f, a, b, n):
    """Composite Simpson's rule, week 9 algorithm. n must be even."""
    if n % 2 != 0:
        raise ValueError("n must be even")
    h = (b - a) / n
    XI0 = f(a) + f(b)
    XI1 = 0.0   # sum of f(x_{2i-1}) (odd nodes)
    XI2 = 0.0   # sum of f(x_{2i})   (even nodes)
    for i in range(1, n):
        X = a + i * h
        if i % 2 == 0:
            XI2 += f(X)
        else:
            XI1 += f(X)
    return h * (XI0 + 2 * XI2 + 4 * XI1) / 3


# Week 10 table: Gauss-Legendre nodes and coefficients on [-1, 1]
GL_TABLE = {
    2: ([0.5773502692, -0.5773502692],
        [1.0, 1.0]),
    3: ([0.7745966692, 0.0, -0.7745966692],
        [0.5555555556, 0.8888888889, 0.5555555556]),
    4: ([0.8611363116, 0.3399810436, -0.3399810436, -0.8611363116],
        [0.3478548451, 0.6521451549, 0.6521451549, 0.3478548451]),
}


def gauss_legendre(f, a, b, n):
    """n-point Gauss-Legendre on [a, b] via x = ((b-a)t + a + b)/2 (week 10)."""
    nodes, weights = GL_TABLE[n]
    total = 0.0
    for t, w in zip(nodes, weights):
        x = ((b - a) * t + a + b) / 2
        total += w * f(x)
    return (b - a) / 2 * total


def composite_gauss_legendre(f, a, b, n_points, m_panels):
    """Applies n-point Gauss-Legendre on each of m equal subintervals."""
    h = (b - a) / m_panels
    return sum(gauss_legendre(f, a + k * h, a + (k + 1) * h, n_points)
               for k in range(m_panels))


# =============================================================================
# 6. FORCE-FREE FUNCTION F(U)
# =============================================================================

def force_integral(U, alpha=1.0, beta=1.0, method="simpson", n=128, gl_points=4, gl_panels=10,
                   include_2pi=False):
    """
    F(U) = int_0^pi Sigma_z(1, theta) sin(theta) dtheta  (times 2*pi if include_2pi).
    The 2*pi factor from the phi integral does not change where the root is.
    """
    c = get_coefficients(U, alpha, beta)
    g = make_integrand(c)
    if method == "simpson":
        val = composite_simpson(g, 0.0, PI, n)
    elif method == "gauss":
        val = composite_gauss_legendre(g, 0.0, PI, gl_points, gl_panels)
    else:
        raise ValueError("method must be 'simpson' or 'gauss'")
    return 2 * PI * val if include_2pi else val


# =============================================================================
# 7. ROOT FINDING
# =============================================================================

def bisection(F, a, b, tol=1e-10, max_iter=200):
    """Bisection, same structure as BisectionAlgo.py. Returns (root, iterations)."""
    FA = F(a)
    if FA * F(b) > 0:
        raise ValueError("F(a) and F(b) must have opposite signs")
    for i in range(1, max_iter + 1):
        p = a + (b - a) / 2
        FP = F(p)
        if FP == 0 or (b - a) / 2 < tol:
            return p, i
        if FA * FP > 0:
            a, FA = p, FP
        else:
            b = p
    print(f"Bisection failed after {max_iter} iterations")
    return p, max_iter


def secant(F, p0, p1, tol=1e-9, max_iter=100):
    """Secant method. Returns (root, iterations)."""
    q0, q1 = F(p0), F(p1)
    for i in range(1, max_iter + 1):
        if q1 == q0:            # F values identical (roundoff noise): stop
            return p1, i
        p = p1 - q1 * (p1 - p0) / (q1 - q0)
        if abs(p - p1) < tol:
            return p, i
        p0, q0 = p1, q1
        p1, q1 = p, F(p)
    print(f"Secant failed after {max_iter} iterations")
    return p1, max_iter


# =============================================================================
# 8. ANALYTICAL VALIDATION (Question 4)
# =============================================================================
# Exact coefficients: C1 = 3U/2 - 1, D1 = 1 - U/2, C2 = -alpha, D2 = alpha,
# C3 = -beta, D3 = beta. The alpha and beta modes integrate to zero against
# sin(theta), leaving int_0^pi Sigma_z sin(theta) dtheta = 2 - 3U  ->  U = 2/3.

def exact_force_integral(U):
    return 2.0 - 3.0 * U

U_EXACT = 2.0 / 3.0


# =============================================================================
# 9. RUN
# =============================================================================

if __name__ == "__main__":
    alpha, beta = 1.0, 1.0

    print("=" * 70)
    print("QUESTION 3: propulsion speed U from the force-free condition")
    print("=" * 70)

    # --- Coefficients sanity check at U = 2/3 ---
    c = get_coefficients(U_EXACT, alpha, beta)
    print("\nCoefficients at U = 2/3 [C1, D1, C2, D2, C3, D3]:")
    print("  ", [round(x, 10) for x in c])
    print("   expected: [0, 2/3, -1, 1, -1, 1]")

    # --- Quadrature convergence: F(U) at a test U against exact 2 - 3U ---
    U_test = 0.3
    exact = exact_force_integral(U_test)
    print(f"\nQuadrature convergence at U = {U_test} (exact integral = {exact:.12f})")
    print(f"{'method':<28}{'value':>20}{'abs error':>16}")
    for n in [4, 8, 16, 32, 64, 128]:
        val = force_integral(U_test, alpha, beta, "simpson", n=n)
        print(f"{'Simpson n=' + str(n):<28}{val:>20.12f}{abs(val - exact):>16.3e}")
    for npts in [2, 3, 4]:
        val = force_integral(U_test, alpha, beta, "gauss", gl_points=npts, gl_panels=1)
        print(f"{'Gauss-Legendre ' + str(npts) + '-pt':<28}{val:>20.12f}{abs(val - exact):>16.3e}")
    for m in [2, 4, 8]:
        val = force_integral(U_test, alpha, beta, "gauss", gl_points=4, gl_panels=m)
        print(f"{'Composite GL 4-pt, m=' + str(m):<28}{val:>20.12f}{abs(val - exact):>16.3e}")

    # --- Root finding ---
    print("\nRoot finding for F(U) = 0")
    F_simp = lambda U: force_integral(U, alpha, beta, "simpson", n=128)
    F_gauss = lambda U: force_integral(U, alpha, beta, "gauss", gl_points=4, gl_panels=10)

    results = []
    for name, F in [("Simpson", F_simp), ("Gauss-Legendre", F_gauss)]:
        t0 = time.perf_counter()
        Ub, itb = bisection(F, 0.0, 1.0, tol=1e-10)
        tb = time.perf_counter() - t0
        t0 = time.perf_counter()
        Us, its = secant(F, 0.0, 1.0, tol=1e-10)
        ts = time.perf_counter() - t0
        results.append((name, "Bisection", Ub, itb, tb))
        results.append((name, "Secant", Us, its, ts))

    print(f"{'quadrature':<16}{'root finder':<12}{'U':>16}{'|U - 2/3|':>13}{'iters':>7}{'time (s)':>11}")
    for q, rf, Uv, it, tt in results:
        print(f"{q:<16}{rf:<12}{Uv:>16.12f}{abs(Uv - U_EXACT):>13.3e}{it:>7}{tt:>11.4f}")
    print("Note: F(U) is linear in U, so the secant method lands on the root in one step.")

    # --- Effect of the finite-difference step size on U ---
    print("\nEffect of the finite-difference step h on U (Simpson n=128, bisection):")
    print(f"{'h':>10}{'U':>20}{'|U - 2/3|':>14}")
    for h in [1e-1, 1e-2, 1e-3, H_OPT, 1e-4, 1e-5, 1e-6, 1e-8, 1e-10]:
        H_R, H_THETA = h, h
        Uh, _ = bisection(F_simp, 0.0, 1.0, tol=1e-12)  # bisection: robust to roundoff noise at tiny h
        print(f"{h:>10.0e}{Uh:>20.14f}{abs(Uh - U_EXACT):>14.3e}")
    H_R, H_THETA = H_OPT, H_OPT   # reset to the Question 2 optimal h

    # --- U does not depend on alpha, beta ---
    print("\nU for the Question 5 parameter grid (Simpson n=128, secant):")
    print(f"{'alpha':>7}{'beta':>7}{'U':>18}")
    for a_ in [-1, 0, 1]:
        for b_ in [-5, 0, 5]:
            Uab, _ = secant(lambda U: force_integral(U, a_, b_, "simpson", n=128), 0.0, 1.0)
            print(f"{a_:>7}{b_:>7}{Uab:>18.12f}")

    print(f"\nFull double integral at the computed U (should be ~0): "
          f"{force_integral(results[0][2], alpha, beta, include_2pi=True):.3e}")
