#!/usr/bin/env python3
"""
Animate the 2D diffusion ADI solver and save an animated GIF.

This script loads `2D_diffusionADI.py` by path, runs the ADI step repeatedly,
collects frames, and writes `diffusion_ADI.gif`.
"""

import os
import runpy
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation


# Load functions from the solver file
here = os.path.dirname(__file__)
mod = runpy.run_path(os.path.join(here, "2D_diffusionADI.py"))
diffusion_adi_step = mod["diffusion_adi_step"]
initial_condition = mod["initial_condition"]


def run_and_collect_frames(Nx=81, Ny=81, T_final=0.2, nframes=60, dt=1e-3, nu=None):
    x = np.linspace(0.0, 1.0, Nx)
    y = np.linspace(0.0, 1.0, Ny)
    dx = x[1] - x[0]
    dy = y[1] - y[0]

    u = initial_condition(x, y)

    # If caller didn't pass nu, read default from solver main if present
    if nu is None:
        # Try to obtain nu from module global if defined; otherwise use 1e-3
        nu = mod.get("nu", 1e-3)

    frames = []
    snapshot_times = np.linspace(0.0, T_final, nframes)
    t = 0.0
    next_snap = 0
    frames.append(u.copy())
    next_snap = 1

    # March in time using ADI steps, collecting snapshots
    while t < T_final and next_snap < len(snapshot_times):
        # limit final smaller step if necessary
        if t + dt > T_final:
            dt = T_final - t
        u = diffusion_adi_step(u, nu, dx, dy, dt)
        t += dt
        while next_snap < len(snapshot_times) and t >= snapshot_times[next_snap] - 1e-12:
            frames.append(u.copy())
            next_snap += 1

    return x, y, frames


def save_gif(x, y, frames, outname="diffusion_ADI.gif", fps=15):
    allmin = min(f.min() for f in frames)
    allmax = max(f.max() for f in frames)

    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(frames[0].T, origin="lower", extent=(x[0], x[-1], y[0], y[-1]), cmap="inferno", vmin=allmin, vmax=allmax)
    ax.set_title("2D Diffusion (ADI)")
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
        print("Failed to save GIF:", e)


def main():
    import argparse

    p = argparse.ArgumentParser(description="Animate 2D diffusion ADI solver and save GIF")
    p.add_argument("--nu", type=float, default=None, help="diffusion coefficient")
    p.add_argument("--T", type=float, dest="T_final", default=0.2, help="final time")
    p.add_argument("--dt", type=float, default=1e-3, help="time step used by ADI ")
    p.add_argument("--Nx", type=int, default=81, help="grid points in x")
    p.add_argument("--Ny", type=int, default=81, help="grid points in y")
    p.add_argument("--nframes", type=int, default=80, help="number of frames in GIF")
    p.add_argument("--out", type=str, default="diffusion_ADI.gif", help="output filename for GIF")
    p.add_argument("--fps", type=int, default=15, help="frames per second for GIF")
    args = p.parse_args()

    x, y, frames = run_and_collect_frames(Nx=args.Nx, Ny=args.Ny, T_final=args.T_final, nframes=args.nframes, dt=args.dt, nu=args.nu)
    save_gif(x, y, frames, outname=args.out, fps=args.fps)


if __name__ == "__main__":
    main()
