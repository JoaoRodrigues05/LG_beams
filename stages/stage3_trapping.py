# Stage 3: does the particle stay in the trap?

import numpy as np
import matplotlib.pyplot as plt

import config
from physics import force_table
from dynamics import kT, trap, boltzmann, simulate
from tools import say, save_fig, save_results, um, nm


def run():
    rng = np.random.default_rng(config.SEED)
    a = config.RADIUS
    w0 = config.WAIST
    materials = config.MATERIALS

    # figure 1: check the simulation with the Boltzmann distribution
    say(f"Stage 3: Brownian motion, w0 = {w0/um:g} um, a = {a/nm:.0f} nm")
    say(f"distribution of r at {config.POWER:g} W")
    say(f"  {'material':10s}  l  mean r (nm): simulation  Boltzmann   std (nm): simulation  Boltzmann")
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, n in materials.items():
        for j, l in enumerate([0, 1]):
            table = force_table(0, l, w0, config.POWER, a, n)
            t, X, Y, angle, trapped = simulate(table, 200, 0.5, rng, 50)
            r_sim = np.sqrt(X**2 + Y**2)[t > 0.02].flatten()
            r = table["r"]
            prob = boltzmann(table)
            mean = np.trapezoid(r * prob, r)
            std = np.sqrt(np.trapezoid((r - mean)**2 * prob, r))
            say(f"  {name:10s}  {l}  {r_sim.mean()/nm:23.1f}  {mean/nm:9.1f}  {r_sim.std()/nm:21.1f}  {std/nm:9.1f}")
            ax[j].hist(r_sim / um, bins=60, density=True, alpha=0.5, label=name)
            ax[j].plot(r / um, prob * um, "k", lw=1)
            ax[j].set_title(f"l = {l}")
    ax[0].set_xlim(0, 0.4)
    ax[1].set_xlim(0.4, 1.1)
    for j in range(2):
        ax[j].set_xlabel("r (um)")
        ax[j].set_ylabel("probability density (1/um)")
        ax[j].legend()
    fig.suptitle("bars: simulation, lines: Boltzmann distribution")
    save_fig(fig, 3, "fig1_boltzmann.png")

    # figure 2: particles still trapped after 1 s
    say()
    say("particles still trapped after 1 s")
    fig, ax = plt.subplots(1, len(materials), figsize=(5 * len(materials), 4), squeeze=False)
    for j, name in enumerate(materials):
        for l in config.TRAP_L:
            percent = []
            for P in config.TRAP_POWERS:
                table = force_table(0, l, w0, P, a, materials[name])
                t, X, Y, angle, trapped = simulate(table, config.TRAP_PARTICLES, 1.0, rng, 1000)
                percent.append(100 * trapped.mean())
                say(f"  {name:10s}  l = {l}  P = {P:4.2f} W  depth = {trap(table)[1]/kT:6.1f} kT  {percent[-1]:5.1f} %")
            ax[0, j].semilogx(config.TRAP_POWERS, percent, "o-", label=f"l = {l}")
        ax[0, j].set_title(name)
        ax[0, j].set_xlabel("power (W)")
        ax[0, j].set_ylabel("still trapped after 1 s (%)")
        ax[0, j].legend()
    save_fig(fig, 3, "fig2_stability.png")

    # figure 3: path of one particle
    P = config.PATH_POWER
    fig, ax = plt.subplots(1, len(materials), figsize=(5 * len(materials), 5), squeeze=False)
    for j, name in enumerate(materials):
        table = force_table(0, 1, w0, P, a, materials[name])
        r0, depth, torque = trap(table)
        t, X, Y, angle, trapped = simulate(table, 1, 0.5, rng, 1)
        ax[0, j].plot(X[:, 0] / um, Y[:, 0] / um, lw=0.4)
        phi = np.linspace(0, 2 * np.pi, 200)
        ax[0, j].plot(r0 * np.cos(phi) / um, r0 * np.sin(phi) / um, "r--", label="bright ring")
        ax[0, j].set_aspect("equal")
        ax[0, j].set_xlim(-1.8, 1.8)
        ax[0, j].set_ylim(-1.8, 1.8)
        ax[0, j].set_title(f"{name}, l = 1, {P:g} W, depth = {depth/kT:.1f} kT")
        ax[0, j].set_xlabel("x (um)")
        ax[0, j].set_ylabel("y (um)")
        ax[0, j].legend()
    save_fig(fig, 3, "fig3_paths.png")
    save_results(3)
