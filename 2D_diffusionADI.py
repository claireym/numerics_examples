#!/usr/bin/env python3
"""
2D Diffusion Equation with ADI (Approximate Factorization)

PDE:
    u_t = nu (u_xx + u_yy)   on (0,1)x(0,1), u = 0 on boundary.

Numerics:
    - 2nd-order central differences in x and y
    - Peaceman–Rachford ADI scheme
    - Thomas algorithm for tridiagonal systems

This example illustrates multi-dimensional implicit time stepping and
approximate factorization. 

Ref: 
    Moin, P. (2010). Fundamentals of Engineering Numerical Analysis (2nd ed.).
    Cambridge University Press.
"""

import numpy as np
import matplotlib.pyplot as plt


def thomas_solve(a, b, c, d):
    """
    Solve tridiagonal system Ax = d with:
        a: subdiagonal (len n-1)
        b: diagonal   (len n)
        c: superdiag  (len n-1)
    """
    n = len(b)
    cp = np.zeros(n - 1)
    dp = np.zeros(n)

    cp[0] = c[0] / b[0]
    dp[0] = d[0] / b[0]

    for i in range(1, n - 1):
        denom = b[i] - a[i - 1] * cp[i - 1]
        cp[i] = c[i] / denom
        dp[i] = (d[i] - a[i - 1] * dp[i - 1]) / denom

    dp[-1] = (d[-1] - a[-1] * dp[-2]) / (b[-1] - a[-1] * cp[-2])

    x = np.zeros(n)
    x[-1] = dp[-1]
    for i in reversed(range(n - 1)):
        x[i] = dp[i] - cp[i] * x[i + 1]
    return x


def initial_condition(x, y):
    """Gaussian bump in the center."""
    X, Y = np.meshgrid(x, y, indexing="ij")
    return np.exp(-50 * ((X - 0.5) ** 2 + (Y - 0.5) ** 2))


def diffusion_adi_step(u, nu, dx, dy, dt):
    """
    One ADI time step for u_t = nu (u_xx + u_yy) with homogeneous Dirichlet BCs.
    u is (Nx, Ny), including boundary points.
    """
    Nx, Ny = u.shape
    # r_x and r_y correspond to half-step diffusion
    rx = nu * dt / (2.0 * dx * dx)
    ry = nu * dt / (2.0 * dy * dy)

    # Work on interior points only
    u_star = u.copy()

    # --- Step 1: implicit in x, explicit in y ---
    # For each fixed j, solve in i-direction
    for j in range(1, Ny - 1):
        # Right-hand side for interior i
        rhs = u[1:-1, j].copy()
        # Explicit y-part (from u^n)
        rhs += ry * (u[1:-1, j + 1] - 2.0 * u[1:-1, j] + u[1:-1, j - 1])

        # Tridiagonal system in x: (I - rx * A_x) u_star = rhs
        n = Nx - 2
        a = -rx * np.ones(n - 1)
        b = (1.0 + 2.0 * rx) * np.ones(n)
        c = -rx * np.ones(n - 1)

        # Boundary conditions: u=0 at i=0 and i=Nx-1 -> incorporated by b, c, a
        # Solve for interior in x
        u_star[1:-1, j] = thomas_solve(a, b, c, rhs)

    # --- Step 2: implicit in y, explicit in x ---
    u_new = u_star.copy()
    for i in range(1, Nx - 1):
        # Right-hand side for interior j
        rhs = u_star[i, 1:-1].copy()
        # Explicit x-part (from u_star)
        rhs += rx * (u_star[i + 1, 1:-1] - 2.0 * u_star[i, 1:-1] + u_star[i - 1, 1:-1])

        # Tridiagonal system in y: (I - ry * A_y) u^{n+1} = rhs
        n = Ny - 2
        a = -ry * np.ones(n - 1)
        b = (1.0 + 2.0 * ry) * np.ones(n)
        c = -ry * np.ones(n - 1)

        u_new[i, 1:-1] = thomas_solve(a, b, c, rhs)

    # Boundary remains zero (Dirichlet)
    u_new[0, :] = 0.0
    u_new[-1, :] = 0.0
    u_new[:, 0] = 0.0
    u_new[:, -1] = 0.0
    return u_new


def main():
    # Domain and grid
    Lx = 1.0
    Ly = 1.0
    Nx = 81
    Ny = 81
    x = np.linspace(0.0, Lx, Nx)
    y = np.linspace(0.0, Ly, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    # play with 
    nu = 1e-2
    T_final = 0.5
    dt = 1e-3  # ADI is unconditionally stable, but choose moderate dt

    u = initial_condition(x, y)
    u0 = u.copy()

    t = 0.0
    nsteps = int(np.ceil(T_final / dt))
    for n in range(nsteps):
        if t + dt > T_final:
            dt = T_final - t
        u = diffusion_adi_step(u, nu, dx, dy, dt)
        t += dt

    # Plot initial and final fields
    fig, axs = plt.subplots(1, 2, figsize=(10, 4))
    im0 = axs[0].pcolormesh(x, y, u0.T, shading="auto")
    axs[0].set_title("Initial condition")
    fig.colorbar(im0, ax=axs[0])
    im1 = axs[1].pcolormesh(x, y, u.T, shading="auto")
    axs[1].set_title("After diffusion (t = {:.3f})".format(T_final))
    fig.colorbar(im1, ax=axs[1])
    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
