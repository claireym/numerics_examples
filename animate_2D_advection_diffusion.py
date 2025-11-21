#!/usr/bin/env python3
"""
Create a short animated GIF of the 2D advection-diffusion simulation.

This script imports thefrom `2D_advection_diffusion.py`,
runs a short simulation while collecting snapshots, and saves an animated GIF
`advection_diffusion_2d.gif` in the same folder.
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import os
import runpy


here = os.path.dirname(__file__)
mod = runpy.run_path(os.path.join(here, "2D_advection_diffusion.py"))
rk4_step = mod["rk4_step"]
rhs_advection_diffusion_2d = mod["rhs_advection_diffusion_2d"]
initial_condition_2d = mod["initial_condition_2d"]


def run_and_collect_frames(
    a_x=1.0,
    a_y=0.5,
    nu=1e-2,
    Lx=1.0,
    Ly=1.0,
    Nx=128,
    Ny=128,
    T_final=0.4,
    nframes=120,
):
    x = np.linspace(0.0, Lx, Nx, endpoint=False)
    y = np.linspace(0.0, Ly, Ny, endpoint=False)
    dx = Lx / Nx
    dy = Ly / Ny

    u = initial_condition_2d(x, y)

    # time step similar to main solver
    cfl = 0.4
    adv_limits = []
    if abs(a_x) > 0:
        adv_limits.append(dx / abs(a_x))
    if abs(a_y) > 0:
        adv_limits.append(dy / abs(a_y))
    dt_adv = cfl * min(adv_limits) if adv_limits else np.inf
    dt_diff = 0.25 * min(dx ** 2, dy ** 2) / max(nu, 1e-16)
    dt = min(dt_adv, dt_diff)

    # Times at which to sample frames
    snapshot_times = np.linspace(0.0, T_final, nframes)
    frames = []

    t = 0.0
    next_snap = 0
    # Save initial state as first frame
    frames.append(u.copy())
    next_snap = 1

    # march in time, collecting frames when crossing snapshot times
    while t < T_final and next_snap < len(snapshot_times):
        # take one RK4 step 
        if t + dt > T_final:
            dt = T_final - t
        u = rk4_step(u, dt, rhs_advection_diffusion_2d, a_x, a_y, nu, dx, dy)
        t += dt

        
        while next_snap < len(snapshot_times) and t >= snapshot_times[next_snap] - 1e-12:
            frames.append(u.copy())
            next_snap += 1

    return x, y, frames


def save_gif(x, y, frames, outname="advection_diffusion_2d.gif", fps=20):
    
    allmin = min([f.min() for f in frames])
    allmax = max([f.max() for f in frames])

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(frames[0].T, origin="lower", extent=(x[0], x[-1], y[0], y[-1]), cmap="viridis", vmin=allmin, vmax=allmax)
    ax.set_title("Advection–Diffusion 2D")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    fig.colorbar(im, ax=ax)

    def update(i):
        im.set_data(frames[i].T)
        return (im,)

    ani = animation.FuncAnimation(fig, update, frames=len(frames), blit=True)

   
    try:
        ani.save(outname, writer="pillow", fps=fps)
        print(f"Saved animation to {outname}")
    except Exception as e:
        print("Failed to save GIF via Pillow writer:", e)
        # fallback: save frames as PNG sequence
        png_dir = "anim_frames_tmp"
        os.makedirs(png_dir, exist_ok=True)
        for i, f in enumerate(frames):
            fname = os.path.join(png_dir, f"frame_{i:04d}.png")
            plt.imsave(fname, f.T, origin="lower", vmin=allmin, vmax=allmax, cmap="viridis")
        print(f"Wrote PNG frames to {png_dir};.")


def main():
    x, y, frames = run_and_collect_frames(nu=1e-2, Nx=128, Ny=128, nframes=100, T_final=0.4)
    save_gif(x, y, frames, outname="advection_diffusion_2d.gif", fps=20)


if __name__ == "__main__":
    main()
