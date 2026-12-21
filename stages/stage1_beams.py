# Stage 1: LG beams
#  - intensity and phase of some modes
#  - checks at the waist (power, orthonormality, OAM, ring radius, width)
#  - FFT propagation: beam width, Rayleigh range and Gouy phase
#  - paraxial error (exact vs paraxial propagation)

import numpy as np
import matplotlib.pyplot as plt
from scipy.optimize import curve_fit

import config
from physics import *
from tools import make_folder, save_fig, save_results, um

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def run():
    lines.clear()
    folder = make_folder(1)
    beam = Beam(config.S1_WAIST)

    # grid, with the centre at index n//2
    n = config.S1_GRID_POINTS
    dx = 2 * config.S1_GRID_HALF_WIDTH / n
    x = (np.arange(n) - n // 2) * dx
    X, Y = np.meshgrid(x, x)
    dA = dx * dx

    modes = []
    for p in config.S1_P_VALUES:
        for l in config.S1_L_VALUES:
            modes.append((p, l))

    say("Stage 1: LG beam generation and propagation")
    say(f"lambda0 = {beam.wavelength*1e9:.0f} nm, n_m = {beam.n_m}, w0 = {beam.w0/um:.2f} um, "
        f"zR = {beam.zR/um:.2f} um, grid {n}x{n}, dx = {dx/um:.3f} um")
    say()

    # ---------------- figure 1: intensity and phase of a few modes ----------------
    view = 6 * um
    idx = np.where(np.abs(x) <= view)[0]
    a, b = idx[0], idx[-1] + 1
    ext = [-view / um, view / um, -view / um, view / um]
    map_modes = [(0, 0), (0, 1), (0, 3), (1, 1)]
    fig, ax = plt.subplots(2, 4, figsize=(12, 6))
    for j in range(4):
        p, l = map_modes[j]
        u = lg_mode(X, Y, 0.0, p, l, beam)[a:b, a:b]
        I = np.abs(u)**2
        ph = np.angle(u)
        ph[I < 1e-3 * I.max()] = np.nan   # no phase where there is no light
        im1 = ax[0, j].imshow(I / I.max(), extent=ext, origin="lower")
        im2 = ax[1, j].imshow(ph, extent=ext, origin="lower", cmap="hsv", vmin=-np.pi, vmax=np.pi)
        ax[0, j].set_title(f"intensity, p={p}, l={l}")
        ax[1, j].set_title(f"phase, p={p}, l={l}")
        ax[1, j].set_xlabel("x (um)")
    ax[0, 0].set_ylabel("y (um)")
    ax[1, 0].set_ylabel("y (um)")
    fig.colorbar(im1, ax=ax[0, :], label="I / I_max")
    fig.colorbar(im2, ax=ax[1, :], label="phase (rad)")
    fig.suptitle("LG modes at the waist")
    save_fig(fig, folder, "fig1_modes.png")

    # ---------------- checks at the waist ----------------
    say("Checks at the waist (z = 0)")
    fields0 = {}
    for (p, l) in modes:
        fields0[(p, l)] = lg_mode(X, Y, 0.0, p, l, beam)
    allf = dict(fields0)
    allf[(0, -1)] = lg_mode(X, Y, 0.0, 0, -1, beam)
    allf[(0, -3)] = lg_mode(X, Y, 0.0, 0, -3, beam)
    keys = list(allf.keys())
    G = np.zeros((len(keys), len(keys)), dtype=complex)
    for i in range(len(keys)):
        for j in range(len(keys)):
            G[i, j] = overlap(allf[keys[i]], allf[keys[j]], dA)
    offdiag = np.abs(G - np.diag(np.diag(G))).max()
    say(f"  orthonormality: max |<i|j>| (i != j) = {offdiag:.2e}, "
        f"max |<i|i> - 1| = {np.abs(np.diag(G) - 1).max():.2e}  ({len(keys)} modes)")

    say(f"  {'mode':>8} {'power':>8} {'OAM/photon':>11} {'W num/an - 1':>13} {'r_max num/an - 1':>17}")
    for (p, l) in sorted(keys):
        u = allf[(p, l)]
        P = power(u, dA)
        L = measured_oam(u, X, Y, dx)
        W_err = measured_width(u, X, Y, dA) / second_moment_radius(p, l, beam.w0) - 1
        if p == 0 and l != 0:
            r_err = measured_ring_radius(u, x) / ring_radius(l, beam.w0) - 1
            say(f"  LG_{p}^{l:<3d} {P:8.5f} {L:11.5f} {W_err:13.2e} {r_err:17.2e}")
        else:
            say(f"  LG_{p}^{l:<3d} {P:8.5f} {L:11.5f} {W_err:13.2e} {'-':>17}")
    say()

    # ring radius and peak intensity vs l (p = 0), P = 1 W
    ls = np.arange(0, 9)
    r_num = np.zeros(len(ls))
    I_num = np.zeros(len(ls))
    I_an = np.zeros(len(ls))
    for l in ls:
        u = lg_mode(X, Y, 0.0, 0, l, beam)
        if l > 0:
            r_num[l] = measured_ring_radius(u, x)
        I_num[l] = (np.abs(u)**2).max()
        I_an[l] = peak_intensity(l, beam.w0)
    say("Ring radius / peak intensity vs l (p = 0), measured vs analytic:")
    for l in ls[1:]:
        say(f"  l = {l}: r_max err = {r_num[l]/ring_radius(l, beam.w0)-1:+.1e}, "
            f"I_peak/I_gauss = {I_num[l]/I_num[0]:.4f} (analytic {I_an[l]/I_an[0]:.4f})")
    say()

    # ---------------- propagation ----------------
    zs = np.linspace(-config.S1_Z_RANGE, config.S1_Z_RANGE, config.S1_Z_PLANES) * beam.zR

    def W2_model(z, W0, zR):
        return W0**2 * (1 + (z / zR)**2)

    def gouy_model(z, zR, N1):
        return N1 * np.arctan(z / zR)

    say(f"Propagation checks (paraxial angular-spectrum, z in [-{config.S1_Z_RANGE:g} zR, "
        f"{config.S1_Z_RANGE:g} zR], {len(zs)} planes)")
    say(f"  {'mode':>8} {'max|u_num-u_an|/max|u|':>23} {'zR fit/zR-1':>12} {'w0 fit/w0-1':>12} "
        f"{'max Gouy err (rad)':>19} {'zR from Gouy/zR-1':>18}")
    W_meas = {}
    gouy_meas = {}
    N1_fits = []
    for (p, l) in modes:
        u0 = fields0[(p, l)]
        W = []
        g = []
        err = 0
        for z in zs:
            uz = propagate(u0, z, dx, beam)
            ua = lg_mode(X, Y, z, p, l, beam)
            err = max(err, np.abs(uz - ua).max() / np.abs(ua).max())
            W.append(measured_width(uz, X, Y, dA))
            # Gouy phase = phase of the overlap with the mode without its Gouy factor
            ref = lg_mode(X, Y, z, p, l, beam, include_gouy=False)
            g.append(-np.angle(overlap(ref, uz, dA)))
        W = np.array(W)
        g = np.unwrap(np.array(g))
        g = g - 2 * np.pi * np.round(g[len(zs) // 2] / (2 * np.pi))   # make it 0 at z = 0

        N1 = 2 * p + abs(l) + 1
        popt, pcov = curve_fit(W2_model, zs, W**2, p0=[W.min(), beam.zR])
        zR_fit = popt[1]
        w0_fit = popt[0] / np.sqrt(N1)
        popt, pcov = curve_fit(gouy_model, zs, g, p0=[beam.zR, N1])
        zR_gouy = popt[0]
        N1_fits.append(f"LG_{p}^{l}: {popt[1]:.4f}")
        g_err = np.abs(g - N1 * beam.gouy(zs)).max()
        W_meas[(p, l)] = W
        gouy_meas[(p, l)] = g
        say(f"  LG_{p}^{l:<3d} {err:23.2e} {zR_fit/beam.zR-1:12.2e} {w0_fit/beam.w0-1:12.2e} "
            f"{g_err:19.2e} {zR_gouy/beam.zR-1:18.2e}")
    say("  (Gouy fit also returns the prefactor N+1; values: " + ", ".join(N1_fits) + ")")
    say()

    # ---------------- figure 2: beam width and Gouy phase vs z ----------------
    show = [(0, 0), (0, 1), (0, 3), (1, 1), (2, 3)]
    zf = np.linspace(-config.S1_Z_RANGE, config.S1_Z_RANGE, 300) * beam.zR
    fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
    for (p, l) in show:
        N1 = 2 * p + abs(l) + 1
        line, = ax[0].plot(zf / beam.zR, second_moment_radius(p, l, beam.w(zf)) / um, label=f"p={p}, l={l}")
        ax[0].plot(zs[::3] / beam.zR, W_meas[(p, l)][::3] / um, "o", color=line.get_color())
        line, = ax[1].plot(zf / beam.zR, N1 * beam.gouy(zf) / np.pi, label=f"p={p}, l={l}")
        ax[1].plot(zs[::3] / beam.zR, gouy_meas[(p, l)][::3] / np.pi, "o", color=line.get_color())
    ax[0].set_ylabel("second-moment radius W(z) (um)")
    ax[1].set_ylabel("Gouy phase / pi")
    for i in range(2):
        ax[i].set_xlabel("z / zR")
        ax[i].legend()
    fig.suptitle("Lines: analytic formulas, dots: measured from the FFT-propagated field")
    save_fig(fig, folder, "fig2_width_and_gouy.png")

    # ---------------- paraxial error ----------------
    say("Paraxial error: exact Helmholtz vs paraxial propagation to z = 3 zR")
    for w0 in config.S1_PARAXIAL_TEST_WAISTS:
        b2 = Beam(w0)
        theta = b2.wavelength / (np.pi * b2.n_m * w0)
        for (p, l) in [(0, 0), (0, 3)]:
            u0 = lg_mode(X, Y, 0.0, p, l, b2)
            ue = propagate(u0, 3 * b2.zR, dx, b2, exact=True)
            up = propagate(u0, 3 * b2.zR, dx, b2, exact=False)
            dW = measured_width(ue, X, Y, dA) / measured_width(up, X, Y, dA) - 1
            fid = np.abs(overlap(up, ue, dA))**2
            say(f"  w0 = {w0/um:.1f} um (divergence {theta*1e3:.0f} mrad), LG_{p}^{l}: "
                f"W_exact/W_parax - 1 = {dW:+.2e}, |<parax|exact>|^2 = {fid:.5f}")
    say()

    save_results(lines, folder, 1)
