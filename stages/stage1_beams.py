# Stage 1: LG modes and their propagation

import numpy as np
import matplotlib.pyplot as plt

import config
from physics import lg_mode, propagate, rayleigh_range, beam_width, gouy_phase
from tools import say, save_fig, save_results, um


def run():
    w0 = config.WAIST
    zR = rayleigh_range(w0)
    n = config.GRID_POINTS
    dx = 2 * config.GRID_HALF_WIDTH / n
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    dA = dx**2

    def width(u):
        return np.sqrt(2 * np.sum((X**2 + Y**2) * np.abs(u)**2) * dA)

    def oam(u):
        # <u| -i d/dphi |u>
        dudy, dudx = np.gradient(u, dx)
        return np.sum(np.conj(u) * -1j * (X * dudy - Y * dudx)).real * dA

    # figure 1: intensity and phase
    modes = [(0, 0), (0, 1), (0, 2), (1, 1)]
    extent = [x[0] / um, x[-1] / um, x[0] / um, x[-1] / um]
    fig, ax = plt.subplots(2, 4, figsize=(12, 6))
    for j, (p, l) in enumerate(modes):
        u = lg_mode(X, Y, 0, p, l, w0)
        I = np.abs(u)**2
        phase = np.where(I > 1e-3 * I.max(), np.angle(u), np.nan)
        im1 = ax[0, j].imshow(I / I.max(), extent=extent, origin="lower")
        im2 = ax[1, j].imshow(phase, extent=extent, origin="lower", cmap="hsv", vmin=-np.pi, vmax=np.pi)
        ax[0, j].set_title(f"p = {p}, l = {l}")
        ax[1, j].set_xlabel("x (um)")
        for i in range(2):
            ax[i, j].set_xlim(-3, 3)
            ax[i, j].set_ylim(-3, 3)
    ax[0, 0].set_ylabel("y (um)")
    ax[1, 0].set_ylabel("y (um)")
    fig.colorbar(im1, ax=ax[0, :], label="I / I_max")
    fig.colorbar(im2, ax=ax[1, :], label="phase (rad)")
    save_fig(fig, 1, "fig1_modes.png")

    # figure 2: propagate each mode with the FFT and compare with the formulas
    say(f"Stage 1: LG beams, w0 = {w0/um:g} um, zR = {zR/um:.2f} um")
    say("largest error of the FFT propagation between -3 zR and 3 zR")
    say("  p  l   power  OAM/photon   width error   Gouy phase error (rad)")
    zs = np.linspace(-3, 3, config.Z_PLANES) * zR
    fig, ax = plt.subplots(1, 2, figsize=(11, 4))
    for (p, l) in modes:
        u0 = lg_mode(X, Y, 0, p, l, w0)
        W = []
        gouy = []
        for z in zs:
            u = propagate(u0, z, dx)
            W.append(width(u))
            # remove the Gouy phase from the formula, the phase left in the overlap is the measured one
            ref = lg_mode(X, Y, z, p, l, w0) * np.exp(1j * gouy_phase(z, p, l, w0))
            gouy.append(-np.angle(np.sum(np.conj(ref) * u)))
        W = np.array(W)
        gouy = np.unwrap(gouy)
        gouy = gouy - gouy[len(zs) // 2]

        W_formula = beam_width(zs, w0) * np.sqrt(2 * p + abs(l) + 1)
        gouy_formula = gouy_phase(zs, p, l, w0)
        line, = ax[0].plot(zs / zR, W_formula / um, label=f"p = {p}, l = {l}")
        ax[0].plot(zs / zR, W / um, "o", ms=4, color=line.get_color())
        ax[1].plot(zs / zR, gouy_formula / np.pi, color=line.get_color(), label=f"p = {p}, l = {l}")
        ax[1].plot(zs / zR, gouy / np.pi, "o", ms=4, color=line.get_color())
        say(f"  {p}  {l}  {np.sum(np.abs(u0)**2) * dA:6.4f}  {oam(u0):9.3f}  "
            f"{np.abs(W / W_formula - 1).max():12.1e}  {np.abs(gouy - gouy_formula).max():12.1e}")
    ax[0].set_ylabel("beam width (um)")
    ax[1].set_ylabel("Gouy phase / pi")
    for i in range(2):
        ax[i].set_xlabel("z / zR")
        ax[i].legend()
    fig.suptitle("lines: formula, dots: FFT propagation")
    save_fig(fig, 1, "fig2_propagation.png")
    save_results(1)
