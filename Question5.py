import math
import numpy as np
import matplotlib.pyplot as plt # give me the plot!!!
from math import pi

def v_r(r, th, c):
    # The six flow coefficients
    C1, D1, C2, D2, C3, D3 = c

    # Calculate the first velocity mode
    mode1 = (C1 / r + D1 / r**3) * math.cos(th)

    # Calculate the second velocity mode
    mode2 = (1 / 4) * (C2 / r**2 + D2 / r**4) * (1 + 3 * math.cos(2 * th))

    # Calculate the third velocity mode
    mode3 = (1 / 4) * (C3 / r**3 + D3 / r**5) * (math.cos(th) * (-1 + 5 * math.cos(2 * th)))
    # Add the three modes to get the total radial velocity
    return mode1 + mode2 + mode3

def v_theta(r, th, c):
    # Six flow coefficients
    C1, D1, C2, D2, C3, D3 = c

    # Calculate the first velocity mode
    mode1 = -0.5 * (C1 / r + D1 / r**3) * math.sin(th)

    # Calculate the second velocity mode
    mode2 = 0.5 * D2 / r**4 * math.sin(2 * th)

    # Calculate the third velocity mode
    mode3 = (1 / 16) * (C3 / r**3 + 3 * D3 / r**5) * (math.sin(th) * (3 + 5 * math.cos(2 * th)))

    # Add the three modes to get the total tangential velocity
    return mode1 + mode2 + mode3

def get_coefficients(U, alpha, beta):
    # Create the coefficient matrix from the boundary conditions
    A = np.array([
        [1,    1,    0,    0,    0,     0],
        [-0.5, 0.5,  0,    0,    0,     0],
        [0,    0,    1,    1,    0,     0],
        [0,    0,    0,    0.5,  0,     0],
        [0,    0,    0,    0,    1,     1],
        [0,    0,    0,    0,    1/16,  3/16]
    ], dtype=float)
    # Create the right-hand side vector
    b = np.array([U,1 - U,0,alpha / 2,0,beta / 8], dtype=float)
    # Solve the linear system A*c = b
    coefficients = np.linalg.solve(A, b)
    # Return the six coefficients as a list
    return coefficients.tolist()

def bisection(f, a, b, tol=1e-10, max_iter=1000):
    # Evaluate the function at both endpoints
    fa = f(a)
    fb = f(b)
    # Check whether the interval contains a sign change
    if fa * fb > 0:
        raise ValueError("Bisection failed: the interval does not bracket a root.")
    # Repeat the bisection process until the tolerance is reached
    for iteration in range(1, max_iter + 1):
        # Calculate the midpoint of the interval
        midpoint = (a + b) / 2
        # Evaluate the function at the midpoint
        fm = f(midpoint)
        # Stop if the function value or interval width is sufficiently small
        if abs(fm) < tol or (b - a) / 2 < tol:
            return midpoint, iteration
        # Keep the half-interval that contains the sign change
        if fa * fm < 0:
            # The root is between a and midpoint
            b = midpoint
            fb = fm
        else:
            # The root is between midpoint and b
            a = midpoint
            fa = fm
    # Return the last midpoint if the iteration limit is reached.
    return (a + b) / 2, max_iter

def derivative_5point(f, x, h=1e-4):
    # Evaluate the function at the four neighboring points
    f_minus2 = f(x - 2 * h)
    f_minus1 = f(x - h)
    f_plus1 = f(x + h)
    f_plus2 = f(x + 2 * h)
    # Apply the five-point centered difference formula
    derivative = (f_minus2 - 8 * f_minus1 + 8 * f_plus1 - f_plus2) / (12 * h)
    # Return the approximate derivative
    return derivative

def pressure(r, th, c):
    # Coefficients
    C1, D1, C2, D2, C3, D3 = c
    # Calculate the pressure contribution from the first mode
    p1 = C1 / r**2 * math.cos(th)
    # Calculate the pressure contribution from the second mode
    p2 = C2 / (2 * r**3) * (1 + 3 * math.cos(2 * th))
    # Calculate the pressure contribution from the third mode.
    p3 = (5 * C3 / (16 * r**4)) * (3 * math.cos(th) + 5 * math.cos(3 * th))
    # Return the total pressure.
    return p1 + p2 + p3

def sigma_rr(r, th, c):
    # Calculate the pressure at the selected location
    p = pressure(r, th, c)
    # Define radial velocity as a function of radial distance
    radial_function = lambda radius: v_r(radius, th, c)
    # Approximate the radial derivative of radial velocity
    dv_r_dr = derivative_5point(radial_function, r)
    # Calculate and return the radial normal stress
    return -p + 2 * dv_r_dr

def sigma_thetar(r, th, c):
    # Define tangential velocity as a function of radial distance
    tangential_radial_function = (lambda radius: v_theta(radius, th, c))
    # Approximate the radial derivative of tangential velocity
    dv_theta_dr = derivative_5point(tangential_radial_function, r)
    # Define radial velocity as a function of angular position
    radial_angular_function = (lambda angle: v_r(r, angle, c))
    # Approximate the angular derivative of radial velocity
    dv_r_dtheta = derivative_5point(radial_angular_function, th)
    # Calculate the tangential velocity at the current location
    vt = v_theta(r, th, c)
    # Calculate the tangential shear stress
    stress = (dv_theta_dr - vt / r + dv_r_dtheta / r)
    # Return the calculated shear stress.
    return stress

# --- Question 5 code starts here! ---

# Finding the magnitude of our velocity:
def velocity_magnitude(r, th, c):
    """Calculating the magnitude of the velocity vector at (r, theta)."""
    vr = v_r(r, th, c) # Evaluates the radial velocity component v_r at (r, th)
    vt = v_theta(r, th, c) # Evaluates the tangential velocity component v_theta at (r, th)
    return math.hypot(vr, vt) # Computes the total velocity magnitude using Euclidean norm

# Finding the exact analytical surface stresses:
def exact_surface_stresses(th, U, alpha, beta):
    """This will calculate the exact analytical (radical and tangential) stresses on the
    surface of the squirmer, where r = 1."""
    C1 = 1.5 * U - 1.0 # Calculates the first pair of flow coefficients
    D1 = 1.0 - 0.5 * U # Also the first pair of flow coefficients to calculate
    C2, D2 = -alpha, alpha # Second pair (alpha) calculations of flow coefficients
    C3, D3 = -beta, beta # Third pair (beta) calculations of flow coefficients

    # The exact pressure at the surface at r = 1:
    p = (C1 * math.cos(th)
        + 0.5 * C2 * (1.0 + 3.0 * math.cos(2.0 * th))
        + (5.0 * C3 / 16.0) * (3.0 * math.cos(th) + 5.0 * math.cos(3.0 * th)))
    # The radial derivative of the radial velocity:
    dvr_dr = ((-C1 - 3.0 * D1) * math.cos(th)
        + 0.25 * (-2.0 * C2 - 4.0 * D2) * (1.0 + 3.0 * math.cos(2.0 * th))
        + 0.25 * (-3.0 * C3 - 5.0 * D3) * math.cos(th) * (-1.0 + 5.0 * math.cos(2.0 * th)))

    s_rr = -p + 2.0 * dvr_dr # Exact radial normal stress: sigma_rr = -p + 2(dv_r/dr)

    # The tangential velocity at the surface r = 1
    vt = v_theta(1.0, th, [C1, D1, C2, D2, C3, D3])

    # Radial derivative of the tangential velocity:
    dvt_dr = ((0.5 * C1 - 1.5 * D1) * math.sin(th)
        - 2.0 * D2 * math.sin(2.0 * th)
        + (1.0 / 16.0) * (-3.0 * C3 - 15.0 * D3) * math.sin(th) * (3.0 + 5.0 * math.cos(2.0 * th)))
    # Angular derivative of the radial velocity:
    dvr_dth = (-(C1 + D1) * math.sin(th)
        - 1.5 * (C2 + D2) * math.sin(2.0 * th)
        + 0.25 * (C3 + D3) * (-math.sin(th) * (-1.0 + 5.0 * math.cos(2.0 * th)) - 10.0 * math.cos(th) * math.sin(2.0 * th)))
    # the exact tangential shear stress: sigma_thetar = dv_theta/dr - v_theta + dv_r/dtheta
    s_tr = dvt_dr - vt + dvr_dth
    # Return the exact stress values, radical stress and tangential:
    return s_rr, s_tr

def linspace(start, stop, num):
    """An evenly spaced grid."""
    if num == 1:
        return [float(start)]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]

# Creating the natural cubic spline.
def natural_cubic_spline(x_nodes, y_nodes):
    """A natural cubic spline through our supplied data points."""
    n = len(x_nodes) - 1 # Number of intervals between data points
    a = np.array(y_nodes, dtype=float) # Store y-values in array

    # Store the spline calculations:
    h = np.zeros(n) # The width of each interval
    alpha = np.zeros(n + 1) # Values used to calculate le spline
    l = np.zeros(n + 1) # Diagonal values in the calculation
    mu = np.zeros(n + 1) # Values used during forward substitution
    z = np.zeros(n + 1) # Intermediate values
    b = np.zeros(n) # Linear coefficients
    c = np.zeros(n + 1) # Quadratic coefficients
    d = np.zeros(n) # Cubic coefficients

    # Calculating the widths of each interval:
    for i in range(n):
        h[i] = x_nodes[i + 1] - x_nodes[i]

    # Calculating the alpha values, describing the change in slopes between intervals:
    for i in range(1, n):
        alpha[i] = (
                3 / h[i] * (a[i + 1] - a[i])
                - 3 / h[i - 1] * (a[i] - a[i - 1])
        )

    # Setting the initial boundary conditions where out natural cubic
    # spline will start with a second deriv. of zero:
    l[0] = 1
    mu[0] = 0
    z[0] = 0

    # Solving the intermediate equations from left to right.
    # Where these calculations will determine the values needed for c:
    for i in range(1, n):
        # Diagonal value to be calculated here:
        l[i] = (
                2 * (x_nodes[i + 1] - x_nodes[i - 1])
                - h[i - 1] * mu[i - 1]
        )
        # Next substitution value calculation:
        mu[i] = h[i] / l[i]
        # Next intermediate value calculation:
        z[i] = (alpha[i] - h[i - 1] * z[i - 1]) / l[i]

    # Second natural boundary condition, where the natual spline ends with
    # second derivative of zero:
    l[n] = 1
    z[n] = 0
    c[n] = 0

    # STEP 6: Calculate spline coefficients
    for j in range(n - 1, -1, -1):
        # The quadratic coefficient:
        c[j] = z[j] - mu[j] * c[j + 1]
        # Linear coefficient:
        b[j] = (
                (a[j + 1] - a[j]) / h[j]
                - h[j] * (c[j + 1] + 2 * c[j]) / 3
        )
        # The cubic coefficient:
        d[j] = (c[j + 1] - c[j]) / (3 * h[j])

    # Return and create the actual spline function to evaluate the spline using S(x):
    return make_natural_spline(x_nodes, a[:n], b, c[:n], d)

def make_natural_spline(x_nodes, a, b, c, d):
    """This is where we will actually create a function that will
    evaluate the cubic spline."""
    # Defining function that evaluates the spline at x.
    def S(x):
        n = len(x_nodes) - 1 # Number of intervals
        for j in range(n): # Verify each interval to find where x is at
            # Verify if x is within our current interval:
            if x_nodes[j] <= x <= x_nodes[j + 1]:
                difference = x - x_nodes[j] # Distance from left endpoint calculation
                # Evaluates the cubic polynomial of the interval:
                return (
                        a[j]
                        + b[j] * difference
                        + c[j] * difference**2
                        + d[j] * difference**3
                )
        # Gives an error notice if x is outside the interpolation range:
        raise ValueError("x must be within the interpolation interval.")

    return S # Returns the spline evaluation function

# For ||v|| - v_target = 0, v_target will be set as 0.01 to represent 1% of the velocity decay
def run_question_5a(U=2.0 / 3.0, v_target=0.01):
    """Time to find the radical distance r where |v(r,theta)| - v_target = 0.
    Will be using the bisection method to find the distance and the cubic splines to approximate
    the velocity decay between our sampled points."""

    print("Question 5a: Velocity decay & 1D cubic splines")
    print(f"{'alpha':>7}{'beta':>7}{'r* front (pi/2)':>18}{'iters':>7}{'r* back (-pi/2)':>18}{'iters':>7}")

    alphas = [-1.0, 0.0, 1.0] # Our alpha values where the parameter is {−1, 0, 1}
    betas = [-5.0, 0.0, 5.0] # And our beta values where the parameter is {−5, 0, 5}
    r_coarse = linspace(1.0, 10.0, 16) # 16 coarse radial points to construct the cubic splines
    r_fine = linspace(1.0, 10.0, 300) # 300 fine radial points for smoother graphs

    # Repeat the experimento for every alpha value:
    for alpha in alphas:
        # Repeat the experiment for every beta value:
        for beta in betas:
            # Calculates the flow coefficients for the current alpha and beta
            c = get_coefficients(U, alpha, beta)
            # Using the bisection method to find where the front and back velocity reaches to v_target,
            # where our front direction is theta = (pi/2) and back direction is theta = (-pi/2)
            r_front, it_f = bisection(lambda r: velocity_magnitude(r, pi / 2.0, c) - v_target, 1.2, 50.0, tol=1e-10)
            r_back, it_b = bisection(lambda r: velocity_magnitude(r, -pi / 2.0, c) - v_target, 1.2, 50.0, tol=1e-10)
            # Printing our calculated decay distances and its bisection iterations:
            print(f"{alpha:>7.1f}{beta:>7.1f}{r_front:>18.6f}{it_f:>7}{r_back:>18.6f}{it_b:>7}")

            # The exact velocity magnitudes at the coarse front and back points:
            v_coarse_f = [velocity_magnitude(r, pi / 2.0, c) for r in r_coarse]
            v_coarse_b = [velocity_magnitude(r, -pi / 2.0, c) for r in r_coarse]

            # Construct a natural cubic spline for the front and back velocity values:
            spline_f = natural_cubic_spline(r_coarse, v_coarse_f)
            spline_b = natural_cubic_spline(r_coarse, v_coarse_b)

            # Plots
            fig, axes = plt.subplots(1, 2, figsize=(11, 4.2), sharey=True)
            fig.suptitle(rf"Velocity Decay: $\alpha = {alpha}$, $\beta = {beta}$ ($v_{{target}} = {v_target}$)")
            for ax, title, th_val, v_c, sp_fn, r_st in [
                (axes[0], r"Front ($\theta = \pi/2$)", pi / 2.0, v_coarse_f, spline_f, r_front),
                (axes[1], r"Back ($\theta = -\pi/2$)", -pi / 2.0, v_coarse_b, spline_b, r_back),
            ]:
                ax.plot(r_fine, [velocity_magnitude(r, th_val, c) for r in r_fine], "k-", lw=1.8, label=r"Exact $|\vec{v}(r)|$")
                ax.plot(r_fine, [sp_fn(r) for r in r_fine], "r--", lw=1.5, label="1D Cubic Spline")
                ax.plot(r_coarse, v_c, "bo", ms=5, label="Sampled Nodes")
                if r_st <= 10.0:
                    ax.plot(r_st, v_target, "g*", ms=11, label=f"Decay r* = {r_st:.2f}")
                else:
                    ax.axhline(v_target, color="g", ls=":", label=f"Decay r* = {r_st:.2f} (>10)")
                ax.set_title(title)
                ax.set_xlabel("Radial Distance r")
                ax.grid(True, alpha=0.3)
                ax.legend(fontsize=8)

            axes[0].set_ylabel(r"Velocity Magnitude $|\vec{v}|$")
            plt.tight_layout()
            plt.show()

def run_question_5b(U=2.0 / 3.0):
    """Plotting the radial and tangential stresses on the squirmer's surface,
    where it is located at r = 1. This is where we will compare the exact
    analytical stress curves, numerical stress values at sampled angles,
    and the natural cubic spline approximations."""

    print("Question 5b: Surface stresses at r = 1 & 1D cubic splines")

    cases = [(-1.0, 5.0), (0.0, 0.0), (1.0, -5.0)] # Parameter combinations chosen
    theta_coarse = linspace(0.0, pi, 13) # 13 coarse angular points between 0 and pi, points used to construct the splines
    theta_fine = linspace(0.0, pi, 300) # 300 fine angular points for smooth plots and error calculations

    # Repeat calculations for each selected alpha and beta from our combination:
    for alpha, beta in cases:
        # Solves for flow coefficients for the current parameter values
        c = get_coefficients(U, alpha, beta)
        s_rr_num = [sigma_rr(1.0, th, c) for th in theta_coarse] # The numerical radial stress at each coarse angle
        s_tr_num = [sigma_thetar(1.0, th, c) for th in theta_coarse] # The numerical tangential stress at each coarse angle

        # Creating a natural cubic spline for the radical asn tangential stresses:
        spline_rr = natural_cubic_spline(theta_coarse, s_rr_num)
        spline_tr = natural_cubic_spline(theta_coarse, s_tr_num)

        # The exact analytical stress of our radical and tangential at every fine angle:
        s_rr_exact = [exact_surface_stresses(th, U, alpha, beta)[0] for th in theta_fine]
        s_tr_exact = [exact_surface_stresses(th, U, alpha, beta)[1] for th in theta_fine]

        # Calculation for the maximum absolute error for the radical and tangential stress,
        # also comparing our spline with our exact analytical value:
        max_err_rr = max(abs(spline_rr(th) - ex) for th, ex in zip(theta_fine, s_rr_exact))
        max_err_tr = max(abs(spline_tr(th) - ex) for th, ex in zip(theta_fine, s_tr_exact))
        # Printing the maximum errors for our current alpha and beta values:
        print(f"alpha = {alpha:>4.1f}, beta = {beta:>4.1f} | max spline error: "
        f"sigma_rr = {max_err_rr:.3e}, sigma_thetar = {max_err_tr:.3e}")

        # Plots
        fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
        fig.suptitle(rf"Surface Stresses at $r = 1$: $\alpha = {alpha}$, $\beta = {beta}$")

        axes[0].plot(theta_fine, s_rr_exact, "k-", lw=1.8, label=r"Exact $\sigma_{rr}$")
        axes[0].plot(theta_fine, [spline_rr(th) for th in theta_fine], "r--", lw=1.5, label="1D Cubic Spline")
        axes[0].plot(theta_coarse, s_rr_num, "bo", ms=5, label="5-pt FD Nodes")
        axes[0].set_title(r"Normal Stress $\sigma_{rr}(1, \theta)$")
        axes[0].set_xlabel(r"Polar Angle $\theta$ (rad)")
        axes[0].set_ylabel("Stress")
        axes[0].grid(True, alpha=0.3)
        axes[0].legend(fontsize=8)

        axes[1].plot(theta_fine, s_tr_exact, "k-", lw=1.8, label=r"Exact $\sigma_{\theta r}$")
        axes[1].plot(theta_fine, [spline_tr(th) for th in theta_fine], "r--", lw=1.5, label="1D Cubic Spline")
        axes[1].plot(theta_coarse, s_tr_num, "bo", ms=5, label="5-pt FD Nodes")
        axes[1].set_title(r"Shear Stress $\sigma_{\theta r}(1, \theta)$")
        axes[1].set_xlabel(r"Polar Angle $\theta$ (rad)")
        axes[1].grid(True, alpha=0.3)
        axes[1].legend(fontsize=8)

        plt.tight_layout()
        plt.show()

if __name__ == "__main__":
    U_SPEED = 2.0 / 3.0
    run_question_5a(U=U_SPEED, v_target=0.01)
    run_question_5b(U=U_SPEED)