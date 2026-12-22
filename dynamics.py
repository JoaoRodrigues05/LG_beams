# Brownian motion of a particle in the plane z = 0

import numpy as np
from scipy.constants import k as kB

import config

kT = kB * config.TEMPERATURE


def drag(a):
    return 6 * np.pi * config.VISCOSITY * a


def trap(table):
    # radius and depth of the trap, and torque there
    i = np.argmin(table["U"])
    r0 = table["r"][i]
    depth = -table["U"][i]
    torque = r0 * table["Fphi"][i]
    return r0, depth, torque


def escape_radius(table):
    # where U is back to 2% of its minimum
    r, U = table["r"], table["U"]
    outside = (r > r[np.argmin(U)]) & (U > 0.02 * U.min())
    return r[outside][0]


def boltzmann(table):
    # probability density of r in equilibrium
    r, U = table["r"], table["U"]
    prob = r * np.exp(-(U - U.min()) / kT)
    prob[r > escape_radius(table)] = 0
    return prob / np.trapezoid(prob, r)


def mean_speed(table):
    # angular speed Fphi / (drag r), averaged over the Boltzmann distribution
    r = table["r"][1:]
    omega = table["Fphi"][1:] / (drag(config.RADIUS) * r)
    return np.trapezoid(boltzmann(table)[1:] * omega, r)


def simulate(table, N, time, rng, record_every=10):
    # N particles start at the potential minimum and stop if they escape
    dt = config.DT
    gamma = drag(config.RADIUS)
    noise = np.sqrt(2 * kT / gamma * dt)
    r0 = trap(table)[0]
    r_escape = escape_radius(table)

    theta = rng.uniform(0, 2 * np.pi, N)
    x = r0 * np.cos(theta)
    y = r0 * np.sin(theta)
    trapped = np.ones(N, dtype=bool)
    X, Y, angle = [x], [y], [theta]

    for step in range(1, round(time / dt) + 1):
        r = np.sqrt(x**2 + y**2) + 1e-15
        Fr = np.interp(r, table["r"], table["Fr"])
        Fphi = np.interp(r, table["r"], table["Fphi"])
        Fx = (Fr * x - Fphi * y) / r
        Fy = (Fr * y + Fphi * x) / r
        x_new = x + trapped * (Fx / gamma * dt + noise * rng.standard_normal(N))
        y_new = y + trapped * (Fy / gamma * dt + noise * rng.standard_normal(N))

        # angle turned in this step
        theta = theta + np.arctan2(x * y_new - y * x_new, x * x_new + y * y_new)
        x, y = x_new, y_new
        trapped = trapped & (np.sqrt(x**2 + y**2) < r_escape)

        if step % record_every == 0:
            X.append(x)
            Y.append(y)
            angle.append(theta)

    t = np.arange(len(X)) * dt * record_every
    return t, np.array(X), np.array(Y), np.array(angle), trapped
