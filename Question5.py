import math

# Finding the magnitude of our velocity at (r, theta, coefficient)
def velocity_magnitude(r, th, c):
    """Using the Euclidean norm ||v|| = sqrt(v_r^2 + v_theta^2) to get our magnitude."""
    vr = v_r(r, th, c) # Evaluates the radial velocity component v_r at (r, th)
    vt = v_theta(r, th, c) # Evaluates the tangential velocity component v_theta at (r, th)
    return math.hypot(vr, vt) # Computes the Euclidean norm sqrt(vr^2 + vt^2)

def exact_surface_stresses(th, U, alpha, beta):
    """This will be the exact analytical stresses at r = 1 for validation."""
    C1 = 1.5 * U - 1.0
    D1 = 1.0 - 0.5 * U
    C2, D2 = -alpha, alpha
    C3, D3 = -beta, beta

    # The exact pressure p(1, theta) and radial derivative dv_r/dr at r = 1
    p = (C1 * math.cos(th)
        + 0.5 * C2 * (1.0 + 3.0 * math.cos(2.0 * th))
        + (5.0 * C3 / 16.0) * (3.0 * math.cos(th) + 5.0 * math.cos(3.0 * th)))

    dvr_dr = ((-C1 - 3.0 * D1) * math.cos(th)
        + 0.25 * (-2.0 * C2 - 4.0 * D2) * (1.0 + 3.0 * math.cos(2.0 * th))
        + 0.25 * (-3.0 * C3 - 5.0 * D3) * math.cos(th) * (-1.0 + 5.0 * math.cos(2.0 * th)))

    s_rr = -p + 2.0 * dvr_dr # Computes the exact radial stress: sigma_rr = -p + 2*(dv_r/dr)

    # The exact tangential velocity v_theta and partial derivatives dv_theta/dr, dv_r/dtheta at r = 1
    vt = v_theta(1.0, th, [C1, D1, C2, D2, C3, D3])
    dvt_dr = ((0.5 * C1 - 1.5 * D1) * math.sin(th)
        - 2.0 * D2 * math.sin(2.0 * th)
        + (1.0 / 16.0) * (-3.0 * C3 - 15.0 * D3) * math.sin(th) * (3.0 + 5.0 * math.cos(2.0 * th)))

    dvr_dth = (-(C1 + D1) * math.sin(th)
        - 1.5 * (C2 + D2) * math.sin(2.0 * th)
        + 0.25 * (C3 + D3) * (-math.sin(th) * (-1.0 + 5.0 * math.cos(2.0 * th)) - 10.0 * math.cos(th) * math.sin(2.0 * th)))

    s_tr = dvt_dr - vt + dvr_dth # Computes the exact tangential stress: sigma_thetar = dv_theta/dr - v_theta + dv_r/dtheta

    return s_rr, s_tr # Returns the tuple of exact (radical stress, tangential stress) at the surface

def linspace(start, stop, num):
    """An evenly spaced grid."""
    if num == 1:
        return [float(start)]
    step = (stop - start) / (num - 1)
    return [start + i * step for i in range(num)]

# Creating the natural cubic spline---needs to be constructed!
def natural_cubic_spline(x_nodes, y_nodes):
    """This will construct a 1D natural cubic spline interpolant S(x) through sorted
    knots (x_nodes, y_nodes) with natural boundary conditions S''(x_0) = S''(x_n) = 0."""
    # ......

# For ||v|| - v_target = 0, v_target will be set as 0.01 to represent 1% of the velocity decay,
# but v_target can be set to anything (0.05 for example)
def run_question_5a(U=2.0 / 3.0, v_target=0.01):
    print("Question 5a: Velocity decay root-finding & 1D cubic splines")
    print(f"{'alpha':>7}{'beta':>7}{'r* front (pi/2)':>18}{'iters':>7}{'r* back (-pi/2)':>18}{'iters':>7}")

    alphas = [-1.0, 0.0, 1.0] # Values of the parameters alpha = {−1, 0, 1}
    betas = [-5.0, 0.0, 5.0] # Values of the parameters beta = {−5, 0, 5}
    r_coarse = linspace(1.0, 10.0, 16) # Coarse radial grid of 16 knots to build the cubic spline
    r_fine = linspace(1.0, 10.0, 300) # Dense radial grid of 300 points for smooth plotting and error comparison

    for alpha in alphas:
        for beta in betas:
            # Solves the linear system for flow coefficients at alpha, beta.
            c = get_coefficients(U, alpha, beta)
            # Find the decay distance r where ||v|| drops to v_target at front (pi/2) and back (-pi/2).
            r_front, it_f = bisection(lambda r: velocity_magnitude(r, pi / 2.0, c) - v_target, 1.2, 50.0, tol=1e-10)
            r_back, it_b = bisection(lambda r: velocity_magnitude(r, -pi / 2.0, c) - v_target, 1.2, 50.0, tol=1e-10)
            print(f"{alpha:>7.1f}{beta:>7.1f}{r_front:>18.6f}{it_f:>7}{r_back:>18.6f}{it_b:>7}")

            v_coarse_f = [velocity_magnitude(r, pi / 2.0, c) for r in r_coarse] # Sample exact ||v|| along front axis at coarse knots
            v_coarse_b = [velocity_magnitude(r, -pi / 2.0, c) for r in r_coarse] # Sample exact ||v|| along back axis at coarse knots
            spline_f = natural_cubic_spline(r_coarse, v_coarse_f) # Constructs a 1D natural cubic spline for front velocity decay
            spline_b = natural_cubic_spline(r_coarse, v_coarse_b) # Construct 1D natural cubic spline for back velocity decay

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

# (b) Pick two or three parameter combinations {α, β} from your previous experiments,
# and plot the radial (σrr) and tangential (σθr) forces on the surface of the
# squirmer (r = 1) by constructing a 1D cubic spline interpolation to estimate
# the forces at un-sampled intermediate point and compare against the exact analytical curves.

def run_question_5b(U=2.0 / 3.0):
    print("Question 5b: Surface stresses at r = 1 & 1D cubic splines")

    cases = [(-1.0, 5.0), (0.0, 0.0), (1.0, -5.0)] # Chosen parameter combinations.
    theta_coarse = linspace(0.0, pi, 13) # Coarse angular grid of 13 knots from 0 to pi for spline interpolation
    theta_fine = linspace(0.0, pi, 300) # Dense angular grid of 300 points to evaluate exact curves and interpolation error

    for alpha, beta in cases:
        # Solves for flow expansion coefficients for the current (alpha, beta) pair.
        c = get_coefficients(U, alpha, beta)
        s_rr_num = [sigma_rr(1.0, th, c) for th in theta_coarse] # Computes the numerical normal stress sigma_rr at coarse angles
        s_tr_num = [sigma_thetar(1.0, th, c) for th in theta_coarse] # Computes the numerical shear stress sigma_thetar at coarse angles

        spline_rr = natural_cubic_spline(theta_coarse, s_rr_num) # Fit 1D natural cubic spline to numerical normal stress
        spline_tr = natural_cubic_spline(theta_coarse, s_tr_num) # Fit 1D natural cubic spline to numerical shear stress

        s_rr_exact = [exact_surface_stresses(th, U, alpha, beta)[0] for th in theta_fine] # Evaluate exact analytical sigma_rr on fine grid
        s_tr_exact = [exact_surface_stresses(th, U, alpha, beta)[1] for th in theta_fine] # Evaluate exact analytical sigma_thetar on fine grid

        # Computes the maximum absolute error (L-infinity norm) between cubic spline and exact analytical stress across fine grid
        max_err_rr = max(abs(spline_rr(th) - ex) for th, ex in zip(theta_fine, s_rr_exact))
        max_err_tr = max(abs(spline_tr(th) - ex) for th, ex in zip(theta_fine, s_tr_exact))
        print(f"alpha = {alpha:>4.1f}, beta = {beta:>4.1f} | max spline error: "
        f"sigma_rr = {max_err_rr:.3e}, sigma_thetar = {max_err_tr:.3e}")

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
