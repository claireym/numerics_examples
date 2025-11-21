#!/usr/bin/env python3
"""
2D Advection–Diffusion Solver (Finite Differences + RK4)

PDE:
    u_t + a_x u_x + a_y u_y = nu (u_xx + u_yy)  on [0,Lx]x[0,Ly], periodic BCs

Numerics:
    - 4th-order central finite differences (periodic)
    - Method of lines in space
    - Explicit RK4 time integration

This mirrors `1D_advection_diffusion.py` but in two dimensions.

Ref: 
    Moin, P. (2010). Fundamentals of Engineering Numerical Analysis (2nd ed.).
    Cambridge University Press.
"""

import numpy as np
import matplotlib.pyplot as plt


def fourth_order_central_first_derivative_axis(u, d, axis):
    """Compute first derivative along axis with 4th-order central differences.
    Periodic using np.roll.
    """
    u_m2 = np.roll(u, 2, axis=axis)
    u_m1 = np.roll(u, 1, axis=axis)
    u_p1 = np.roll(u, -1, axis=axis)
    u_p2 = np.roll(u, -2, axis=axis)
    return (-u_p2 + 8.0 * u_p1 - 8.0 * u_m1 + u_m2) / (12.0 * d)


def fourth_order_central_second_derivative_axis(u, d, axis):
    """Compute second derivative along given axis with 4th-order central differences.
    """
    u_m2 = np.roll(u, 2, axis=axis)
    u_m1 = np.roll(u, 1, axis=axis)
    u_p1 = np.roll(u, -1, axis=axis)
    u_p2 = np.roll(u, -2, axis=axis)
    return (-u_p2 + 16.0 * u_p1 - 30.0 * u + 16.0 * u_m1 - u_m2) / (12.0 * d ** 2)


def rhs_advection_diffusion_2d(u, a_x, a_y, nu, dx, dy):
    """Right-hand side for 2D advection-diffusion: u_t = -a·∇u + nu Δu"""
    ux = fourth_order_central_first_derivative_axis(u, dx, axis=0)
    uy = fourth_order_central_first_derivative_axis(u, dy, axis=1)
    uxx = fourth_order_central_second_derivative_axis(u, dx, axis=0)
    uyy = fourth_order_central_second_derivative_axis(u, dy, axis=1)
    return -a_x * ux - a_y * uy + nu * (uxx + uyy)


def rk4_step(u, dt, rhs, *rhs_args):
    """Single RK4 step for u' = rhs(u, ...)."""
    k1 = rhs(u, *rhs_args)
    k2 = rhs(u + 0.5 * dt * k1, *rhs_args)
    k3 = rhs(u + 0.5 * dt * k2, *rhs_args)
    k4 = rhs(u + dt * k3, *rhs_args)
    return u + (dt / 6.0) * (k1 + 2 * k2 + 2 * k3 + k4)


def initial_condition_2d(x, y):
    """Smooth 2D initial condition: Gaussian + sin product."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    Lx = x[-1] + (x[1] - x[0]) if x.size > 1 else 1.0
    Ly = y[-1] + (y[1] - y[0]) if y.size > 1 else 1.0
    # Gaussian centered at (0.3Lx, 0.5Ly)
    u = np.exp(-100 * ((X - 0.3 * Lx) ** 2 + (Y - 0.5 * Ly) ** 2))
    u += 0.5 * np.sin(2 * np.pi * X / Lx) * np.sin(2 * np.pi * Y / Ly)
    return u


def main():
    # Physical parameters
    a_x = 1.0
    a_y = 0.5
    nu = 1e-2

    # Domain and grid
    Lx = 1.0
    Ly = 1.0
    Nx = 128
    Ny = 128

    x = np.linspace(0.0, Lx, Nx, endpoint=False)
    y = np.linspace(0.0, Ly, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny

    u0 = initial_condition_2d(x, y)
    u = u0.copy()

    # Time step constraints (explicit RK4).- advective CFL and diffusive limit
    cfl = 0.4
    adv_limits = []
    if abs(a_x) > 0:
        adv_limits.append(dx / abs(a_x))
    if abs(a_y) > 0:
        adv_limits.append(dy / abs(a_y))
    dt_adv = cfl * min(adv_limits) if adv_limits else np.inf
    dt_diff = 0.25 * min(dx ** 2, dy ** 2) / max(nu, 1e-16)
    dt = min(dt_adv, dt_diff)

    T_final = 0.2
    print(f"dx={dx:.3e}, dy={dy:.3e}, dt={dt:.3e} (adv_limit={dt_adv:.3e}, diff_limit={dt_diff:.3e})")

    t = 0.0
    nsteps = int(np.ceil(T_final / dt))

    for n in range(nsteps):
        if t + dt > T_final:
            dt = T_final - t
        u = rk4_step(u, dt, rhs_advection_diffusion_2d, a_x, a_y, nu, dx, dy)
        t += dt

    # Plot initial and final
    Xc = x
    Yc = y
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    im0 = axs[0].pcolormesh(Xc, Yc, u0.T, shading="auto")
    axs[0].set_title("Initial condition")
    fig.colorbar(im0, ax=axs[0])

    im1 = axs[1].pcolormesh(Xc, Yc, u.T, shading="auto")
    axs[1].set_title("Final solution")
    fig.colorbar(im1, ax=axs[1])

    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
