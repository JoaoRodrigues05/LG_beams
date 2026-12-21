# dynamics.py
# Brownian motion of a particle in the focal plane (z = 0).
#
# At z = 0 the intensity only depends on r and the phase is l*phi, so the force has
# a radial part F_r(r) and an azimuthal part F_phi(r). We compute them once on a fine
# radial grid (along +x, where Fx = F_r and Fy = F_phi) and interpolate in the simulation.
#
# Euler-Maruyama step:  x_new = x + F/gamma dt + sqrt(2 D dt) * random normal,  D = kT/gamma

import numpy as np
from scipy.constants import k as kB
from scipy.integrate import cumulative_trapezoid

import config
from physics import forces

kT = kB * config.TEMPERATURE


def radial_table(p, l, beam, P, alpha, r=None):
    if r is None:
        r_max = 6 * beam.w0 * np.sqrt(2 * p + abs(l) + 1)
        r = np.linspace(0, r_max, 20001)
    x = np.maximum(r, 1e-12)   # avoid r = 0
    F_grad, F_nc, U, u = forces(x, np.zeros(len(x)), 0.0, p, l, beam, P, alpha)
    table = {}
    table["r"] = r
    table["Fr"] = F_grad[0] + F_nc[0]
    table["Fphi"] = F_grad[1] + F_nc[1]
    table["Fphi"][r == 0] = 0
    table["Fphi_grad"] = F_grad[1]
    table["U"] = U
    table["u"] = u
    return table


def find_trap(table):
    # index of the deepest local minimum of U (the axis counts too)
    # the last 10% of the grid is skipped because U goes to 0 there
    # returns None if there is no minimum
    U = table["U"]
    best = None
    if U[0] <= U[1]:
        best = 0
    for j in range(1, int(0.9 * len(U))):
        if U[j] <= U[j - 1] and U[j] <= U[j + 1]:
            if best is None or U[j] < U[best]:
                best = j
    return best


def trap_depth(table, i0):
    # the particle can only escape outwards, so the barrier is the max of U outside the minimum
    return table["U"][i0:].max() - table["U"][i0]


def escape_radius(table, i0):
    r = table["r"]
    U = table["U"]
    out = np.where((r > r[i0]) & (U > config.ESCAPE_FRACTION * U.min()))[0]
    return r[out[0]]


def boltzmann_weights(table, i0):
    # p(r) ~ r exp(-U/kT) inside the trap, normalised
    r = table["r"]
    U = table["U"]
    w = r * np.exp(-(U - U.min()) / kT)
    w[r >= escape_radius(table, i0)] = 0
    return w / np.trapezoid(w, r)


def force_xy(table, x, y):
    r = np.sqrt(x**2 + y**2)
    Fr = np.interp(r, table["r"], table["Fr"], right=0)
    Fphi = np.interp(r, table["r"], table["Fphi"], right=0)
    r[r == 0] = 1.0
    cos = x / r
    sin = y / r
    return Fr * cos - Fphi * sin, Fr * sin + Fphi * cos


def simulate(table, gamma, dt, n_steps, x0, y0, rng, record_every=1, r_escape=None):
    # simulates N particles starting at (x0, y0)
    # returns times, X, Y, unwrapped angle, and the escape time of each particle
    # (inf if it never escaped; escaped particles stop moving)
    x = np.array(x0, dtype=float)
    y = np.array(y0, dtype=float)
    N = len(x)
    noise = np.sqrt(2 * kT / gamma * dt)

    n_rec = n_steps // record_every + 1
    X = np.zeros((n_rec, N))
    Y = np.zeros((n_rec, N))
    TH = np.zeros((n_rec, N))
    theta = np.arctan2(y, x)
    X[0] = x
    Y[0] = y
    TH[0] = theta
    t_escape = np.full(N, np.inf)
    alive = np.ones(N, dtype=bool)

    k = 1
    for n in range(1, n_steps + 1):
        Fx, Fy = force_xy(table, x, y)
        x_new = x + Fx / gamma * dt + noise * rng.standard_normal(N)
        y_new = y + Fy / gamma * dt + noise * rng.standard_normal(N)
        x_new = np.where(alive, x_new, x)
        y_new = np.where(alive, y_new, y)

        # angle change, brought back to (-pi, pi)
        dth = np.arctan2(y_new, x_new) - np.arctan2(y, x)
        dth = (dth + np.pi) % (2 * np.pi) - np.pi
        theta = theta + dth
        x = x_new
        y = y_new

        if r_escape is not None:
            out = alive & (np.sqrt(x**2 + y**2) > r_escape)
            t_escape[out] = n * dt
            alive[out] = False

        if n % record_every == 0:
            X[k] = x
            Y[k] = y
            TH[k] = theta
            k += 1

    t = np.arange(n_rec) * dt * record_every
    return t, X, Y, TH, t_escape


def mean_first_passage_time(table, gamma, r_start, r_escape):
    # exact mean escape time for 2D motion in U(r), from r_start to r_escape:
    # T = int_{r_start}^{r_escape} exp(U(r')/kT)/(D r') [int_0^r' r'' exp(-U(r'')/kT) dr''] dr'
    D = kT / gamma
    keep = table["r"] <= r_escape
    r = table["r"][keep]
    U = table["U"][keep] - table["U"].min()
    inner = cumulative_trapezoid(r * np.exp(-U / kT), r, initial=0)
    f = np.zeros(len(r))
    f[1:] = np.exp(U[1:] / kT) / (D * r[1:]) * inner[1:]
    m = r >= r_start
    return np.trapezoid(f[m], r[m])
