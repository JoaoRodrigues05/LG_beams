# Stage 5: which particle sizes and powers trap and rotate the particle

import numpy as np
import matplotlib.pyplot as plt

import config
from physics import force_table, k
from dynamics import kT, trap
from tools import say, save_fig, save_results, um, nm


def limits(a, n):
    # powers where the depth reaches TRAP_DEPTH and the torque reaches kT (both grow linearly with power)
    r0, depth, torque = trap(force_table(0, 1, config.WAIST, 1.0, a, n))
    return config.TRAP_DEPTH * kT / depth, kT / torque


def run():
    radii = np.geomspace(*config.MAP_RADII, 60)
    powers = np.geomspace(*config.MAP_POWERS, 200)
    materials = config.MATERIALS
    a_max = 0.5 / k    # limit of the dipole approximation

    say(f"Stage 5: LG_0^1, w0 = {config.WAIST/um:g} um, dipole approximation valid up to a = {a_max/nm:.0f} nm")
    fig, ax = plt.subplots(1, len(materials), figsize=(5 * len(materials), 4), squeeze=False)
    for j, name in enumerate(materials):
        P_trap, P_orbit = np.transpose([limits(a, materials[name]) for a in radii])
        for a in [30e-9, config.RADIUS, a_max]:
            P1, P2 = limits(a, materials[name])
            say(f"  {name:10s}  a = {a/nm:3.0f} nm: trapped above {P1:6.2f} W, torque > kT above {P2:7.2f} W")

        PP, trap_line = np.meshgrid(powers, P_trap)
        orbit_line = np.meshgrid(powers, P_orbit)[1]
        regime = np.zeros(PP.shape)
        regime[PP > trap_line] = 1
        regime[(PP > trap_line) & (PP > orbit_line)] = 2
        image = ax[0, j].pcolormesh(radii / nm, powers, regime.T, vmin=0, vmax=2)
        ax[0, j].axvline(a_max / nm, color="r", ls=":", label="dipole limit")
        ax[0, j].set_xscale("log")
        ax[0, j].set_yscale("log")
        ax[0, j].set_title(name)
        ax[0, j].set_xlabel("particle radius (nm)")
        ax[0, j].legend(loc="lower left")
    ax[0, 0].set_ylabel("power (W)")
    bar = fig.colorbar(image, ax=ax[0, :], ticks=[0, 1, 2])
    bar.ax.set_yticklabels(["not trapped", "trapped,\ntorque < kT", "trapped,\ntorque > kT"])
    save_fig(fig, 5, "fig1_map.png")
    save_results(5)
