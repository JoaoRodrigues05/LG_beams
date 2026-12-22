# Stage 2: trapping potential and OAM torque

import numpy as np
import matplotlib.pyplot as plt

import config
from physics import force_table, ring_radius
from dynamics import kT, drag, trap
from tools import say, save_fig, save_results, um


def run():
    a = config.RADIUS
    w0 = config.WAIST
    P = config.POWER
    materials = config.MATERIALS

    say(f"Stage 2: forces at z = 0, P = {P:g} W, w0 = {w0/um:g} um, a = {a*1e9:.0f} nm")
    say(f"  {'material':10s}  p  l  r0 (um)  depth/kT  P for {config.TRAP_DEPTH:g} kT (W)  torque/kT  speed (rad/s)")
    for name, n in materials.items():
        for (p, l) in config.MODES:
            r0, depth, torque = trap(force_table(p, l, w0, P, a, n))
            speed = torque / (drag(a) * r0**2) if r0 > 0 else 0
            say(f"  {name:10s}  {p}  {l}  {r0/um:7.3f}  {depth/kT:8.1f}  {P*config.TRAP_DEPTH*kT/depth:15.2f}  "
                f"{torque/kT:9.3f}  {speed:13.2f}")

    # figure 1: potential
    fig, ax = plt.subplots(1, len(materials), figsize=(5 * len(materials), 4), squeeze=False)
    for j, name in enumerate(materials):
        for l in [0, 1, 2, 3]:
            table = force_table(0, l, w0, P, a, materials[name])
            ax[0, j].plot(table["r"] / um, table["U"] / kT, label=f"l = {l}")
        ax[0, j].set_xlim(0, 3)
        ax[0, j].set_title(name)
        ax[0, j].set_xlabel("r (um)")
        ax[0, j].set_ylabel("U / kT")
        ax[0, j].legend()
    save_fig(fig, 2, "fig1_potential.png")

    # figure 2: torque and speed vs l, with the same waist or with the same ring radius
    say()
    say("same ring radius for every l (w0 changes)")
    say(f"  {'material':10s}  l  w0 (um)  torque/kT  speed (rad/s)")
    ls = [1, 2, 3, 4, 5, 6]
    r_ring = ring_radius(3, w0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for name, n in materials.items():
        torque1, speed1, torque2, speed2 = [], [], [], []
        for l in ls:
            r0, depth, torque = trap(force_table(0, l, w0, P, a, n))
            torque1.append(torque / kT)
            speed1.append(torque / (drag(a) * r0**2))
            w = r_ring * np.sqrt(2 / l)
            r0, depth, torque = trap(force_table(0, l, w, P, a, n))
            torque2.append(torque / kT)
            speed2.append(torque / (drag(a) * r0**2))
            say(f"  {name:10s}  {l}  {w/um:7.3f}  {torque2[-1]:9.3f}  {speed2[-1]:13.2f}")
        line, = ax[0].semilogy(ls, torque1, "o-", label=f"{name}, same waist")
        ax[0].semilogy(ls, torque2, "s--", color=line.get_color(), label=f"{name}, same ring")
        ax[1].semilogy(ls, speed1, "o-", color=line.get_color(), label=f"{name}, same waist")
        ax[1].semilogy(ls, speed2, "s--", color=line.get_color(), label=f"{name}, same ring")
    ax[0].set_ylabel("torque / kT")
    ax[1].set_ylabel("angular speed (rad/s)")
    for i in range(2):
        ax[i].set_xlabel("l")
        ax[i].legend(fontsize=8)
    save_fig(fig, 2, "fig2_torque_and_speed.png")
    save_results(2)
