# Stage 4: rotation around the ring

import numpy as np
import matplotlib.pyplot as plt

import config
from physics import force_table
from dynamics import kT, trap, mean_speed, simulate
from tools import say, save_fig, save_results, um


def run():
    rng = np.random.default_rng(config.SEED)
    P = config.POWER
    materials = config.MATERIALS
    say(f"Stage 4: orbits, P = {P:g} W, w0 = {config.WAIST/um:g} um, {config.ORBIT_PARTICLES} particles, {config.ORBIT_TIME:g} s")
    say(f"  {'material':10s}   l  depth/kT  torque/kT  speed (rad/s): simulation  prediction  escaped")

    fig1, ax1 = plt.subplots(1, len(materials), figsize=(5 * len(materials), 4), squeeze=False)
    fig2, ax2 = plt.subplots(1, len(materials), figsize=(5 * len(materials), 4), squeeze=False)
    for j, name in enumerate(materials):
        speeds, errors, predictions = [], [], []
        for l in config.ORBIT_L:
            table = force_table(0, l, config.WAIST, P, config.RADIUS, materials[name])
            r0, depth, torque = trap(table)
            t, X, Y, angle, trapped = simulate(table, config.ORBIT_PARTICLES, config.ORBIT_TIME, rng, 500)
            turned = (angle - angle[0])[:, trapped]    # only the particles that did not escape
            speed = turned[-1] / t[-1]
            speeds.append(speed.mean())
            errors.append(speed.std() / np.sqrt(len(speed)))
            predictions.append(mean_speed(table))
            say(f"  {name:10s}  {l:2d}  {depth/kT:8.1f}  {torque/kT:9.3f}  {speeds[-1]:16.2f} +- {errors[-1]:.2f}  "
                f"{predictions[-1]:14.2f}  {np.sum(~trapped):7d}")

            if l == 1:
                ax2[0, j].plot(t, turned[:, :6] / (2 * np.pi), lw=0.8)
                ax2[0, j].plot(t, predictions[-1] * t / (2 * np.pi), "k--", label="predicted mean")
                ax2[0, j].set_title(f"{name}, l = 1, torque = {torque/kT:.2f} kT")

        ax1[0, j].errorbar(config.ORBIT_L, speeds, yerr=errors, fmt="o", capsize=3, label="simulation")
        ax1[0, j].plot(config.ORBIT_L, predictions, "kx", label="prediction")
        ax1[0, j].axhline(0, color="gray", lw=0.5)
        ax1[0, j].set_title(name)
        ax1[0, j].set_xlabel("l")
        ax1[0, j].set_ylabel("angular speed (rad/s)")
        ax1[0, j].legend()
        ax2[0, j].set_xlabel("time (s)")
        ax2[0, j].set_ylabel("turns")
        ax2[0, j].legend()
    save_fig(fig1, 4, "fig1_speed_vs_l.png")
    save_fig(fig2, 4, "fig2_angle_vs_time.png")
    save_results(4)
