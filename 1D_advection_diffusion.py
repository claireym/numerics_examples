#!/usr/bin/env python3
"""
1D Advection–Diffusion Solver (Finite Differences + RK4)

PDE:
    u_t + a u_x = nu u_xx   on x ∈ [0, 1], periodic BCs

Numerics:
    - 4th-order central finite differences (periodic)
    - Method of lines in space
    - Explicit RK4 time integration

This example was implemented as part of teaching numerical methods
for PDEs (advection–diffusion, stability, method of lines).

Ref: 
    Moin, P. (2010). Fundamentals of Engineering Numerical Analysis (2nd ed.).
    Cambridge University Press.
"""

import numpy as np
import matplotlib.pyplot as plt


def fourth_order_central_first_derivative(u, dx):
    """Compute u_x with 4th-order central differences (periodic)."""
    # Periodic shifts
    u_m2 = np.roll(u, 2)
    u_m1 = np.roll(u, 1)
    u_p1 = np.roll(u, -1)
    u_p2 = np.roll(u, -2)
    return (-u_p2 + 8.0 * u_p1 - 8.0 * u_m1 + u_m2) / (12.0 * dx)


def fourth_order_central_second_derivative(u, dx):
    """Compute u_xx with 4th-order central differences (periodic)."""
    u_m2 = np.roll(u, 2)
    u_m1 = np.roll(u, 1)
    u_p1 = np.roll(u, -1)
    u_p2 = np.roll(u, -2)
    return (-u_p2 + 16.0 * u_p1 - 30.0 * u + 16.0 * u_m1 - u_m2) / (12.0 * dx ** 2)


def rhs_advection_diffusion(u, a, nu, dx):
    """Right-hand side: du/dt = -a u_x + nu u_xx."""
    ux = fourth_order_central_first_derivative(u, dx)
    uxx = fourth_order_central_second_derivative(u, dx)
    return -a * ux + nu * uxx


def rk4_step(u, dt, rhs, *rhs_args):
    """Single RK4 step for u' = rhs(u, t)."""
    k1 = rhs(u, *rhs_args)
    k2 = rhs(u + 0.5 * dt * k1, *rhs_args)
    k3 = rhs(u + 0.5 * dt * k2, *rhs_args)
    k4 = rhs(u + dt * k3, *rhs_args)
    return u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def initial_condition(x):
    """ IC: Gaussian + sine."""
    return np.exp(-100 * (x - 0.3) ** 2) + 0.5 * np.sin(2 * np.pi * x)


def main():
    # Parameters
    a = 1.0          # advection speed
    nu = 1e-3        # diffusion coefficient
    L = 1.0          # domain length
    N = 256          # grid points
    T_final = 0.5    # final time

    x = np.linspace(0.0, L, N, endpoint=False)
    dx = L / N

    # Stability: explicit scheme limited by both advection and diffusion
    cfl = 0.4
    dt_adv = cfl * dx / abs(a)
    dt_diff = 0.4 * dx ** 2 / nu  # slightly conservative
    dt = min(dt_adv, dt_diff)

    print(f"dx = {dx:.3e}, dt = {dt:.3e} (adv limit={dt_adv:.3e}, diff limit={dt_diff:.3e})")

    u = initial_condition(x)
    u0 = u.copy()

    t = 0.0
    nsteps = int(np.ceil(T_final / dt))

    for n in range(nsteps):
        if t + dt > T_final:
            dt = T_final - t
        u = rk4_step(u, dt, rhs_advection_diffusion, a, nu, dx)
        t += dt

    # Plot initial vs final
    plt.figure(figsize=(6, 4))
    plt.plot(x, u0, label="initial", lw=2)
    plt.plot(x, u, label="final", lw=2)
    plt.xlabel("x")
    plt.ylabel("u")
    plt.title("1D Advection–Diffusion (RK4 + 4th-order FD)")
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
