#!/usr/bin/env python3
"""
2D Poisson Solver on a Periodic Domain using FFTs

Problem:
    -du = f  on [0, 2\pi] x [0, 2\pi], periodic BCs.

Manufactured solution:
    u(x,y) = sin(x) sin(y)
    => -du = 2 sin(x) sin(y) = f(x,y)

Numerics:
    - Discrete 2D FFT of f
    - Solve (k_x^2 + k_y^2) û = f̂ in Fourier space (for k /= 0)
    - Inverse FFT to recover u
    - Demonstrates spectral accuracy and direct elliptic solve.

Ref: 
    Moin, P. (2010). Fundamentals of Engineering Numerical Analysis (2nd ed.).
    Cambridge University Press.
"""

import numpy as np
import matplotlib.pyplot as plt


def manufactured_solution(x, y):
    X, Y = np.meshgrid(x, y, indexing="ij")
    u = np.sin(X) * np.sin(Y)
    f = 2.0 * np.sin(X) * np.sin(Y)  # -du = 2 sin x sin y
    return u, f


def poisson_fft_solver_2d(f, Lx, Ly):
    """
    Solve -du = f on a periodic domain [0,Lx] x [0,Ly] using FFTs.
    Returns u (real val).
    """
    Nx, Ny = f.shape

    # Wavenumbers for periodic domain: use grid spacing dx,dy = L/N
    dx = Lx / Nx
    dy = Ly / Ny
    kx = 2.0 * np.pi * np.fft.fftfreq(Nx, d=dx)
    ky = 2.0 * np.pi * np.fft.fftfreq(Ny, d=dy)

    KX, KY = np.meshgrid(kx, ky, indexing="ij")
    k2 = KX ** 2 + KY ** 2

    f_hat = np.fft.fftn(f)

    u_hat = np.zeros_like(f_hat, dtype=np.complex128)
    # Avoid division by zero at k=0
    mask = k2 != 0.0
    u_hat[mask] = f_hat[mask] / k2[mask]
    u_hat[~mask] = 0.0

    u = np.fft.ifftn(u_hat).real
    return u


def main():
    # Domain and grid
    Lx = 2.0 * np.pi
    Ly = 2.0 * np.pi
    Nx = 64
    Ny = 64

    x = np.linspace(0.0, Lx, Nx, endpoint=False)
    y = np.linspace(0.0, Ly, Ny, endpoint=False)

    u_true, f = manufactured_solution(x, y)
    u_num = poisson_fft_solver_2d(f, Lx, Ly)

    # Compute error
    err = u_num - u_true
    l2_err = np.sqrt(np.mean(err ** 2))
    print(f"L2 error: {l2_err:.3e}")

    # Plot numerical vs exact
    fig, axs = plt.subplots(1, 3, figsize=(12, 4))
    im0 = axs[0].pcolormesh(x, y, u_true.T, shading="auto")
    axs[0].set_title("Exact solution u_true")
    fig.colorbar(im0, ax=axs[0])

    im1 = axs[1].pcolormesh(x, y, u_num.T, shading="auto")
    axs[1].set_title("Numerical solution u_num")
    fig.colorbar(im1, ax=axs[1])

    im2 = axs[2].pcolormesh(x, y, err.T, shading="auto")
    axs[2].set_title("Error (u_num - u_true)")
    fig.colorbar(im2, ax=axs[2])

    for ax in axs:
        ax.set_xlabel("x")
        ax.set_ylabel("y")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    main()
