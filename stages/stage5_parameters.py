# Stage 5: parameter study (no simulation, only the trap properties at z = 0)
# Stages 2-4 showed that the predictions from the force tables agree with the simulations.
#  1. regime map (particle radius vs power) for polystyrene in LG_0^1
#  2. scaling laws (log-log slopes)
#  3. effect of the particle index (numbers only)
#  4. effect of the beam waist (numbers only)

import numpy as np
import matplotlib.pyplot as plt

import config
from physics import Beam, polarizability, cross_sections, stokes_drag
from dynamics import kT, radial_table, find_trap, trap_depth
from tools import make_folder, save_fig, save_results, um, nm

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def trap_properties(p, l, a, n_p, beam, P):
    # depth, ring radius, torque, Peclet number and orbital speed at the minimum
    alpha0, alpha = polarizability(a, n_p, beam)
    r_max = 6 * beam.w0 * np.sqrt(2 * p + abs(l) + 1)
    tab = radial_table(p, l, beam, P, alpha, np.linspace(0, r_max, 6001))
    i0 = find_trap(tab)
    res = {"U0": 0, "r0": 0, "tau": 0, "Pe": 0, "Om": 0}
    if i0 is None:
        return res
    r0 = tab["r"][i0]
    res["U0"] = trap_depth(tab, i0)
    res["r0"] = r0
    res["tau"] = r0 * tab["Fphi"][i0]
    res["Pe"] = res["tau"] / kT
    if r0 > 0:
        res["Om"] = tab["Fphi"][i0] / (stokes_drag(a) * r0)
    return res


def slope(func, x0, f=1.1):
    # d ln(func) / d ln(x) at x0
    return (np.log(func(x0 * f)) - np.log(func(x0 / f))) / (2 * np.log(f))


def run():
    lines.clear()
    folder = make_folder(5)
    beam = Beam(config.DYN_WAIST)
    n_ps = config.MATERIALS["polystyrene"]
    n_gold = config.MATERIALS["gold"]
    a_ps = config.RADIUS_DIELECTRIC
    a_gold = config.RADIUS_GOLD

    say("Stage 5: parameter study (static trap properties, z = 0)")
    say()

    # ---------------- 1. regime map ----------------
    radii = config.S5_RADII
    powers = config.S5_POWERS
    thr = config.S5_TRAP_THRESHOLD
    # U0 and Pe are proportional to P, so we only compute them at 1 W
    U_1W = np.zeros(len(radii))
    Pe_1W = np.zeros(len(radii))
    for i in range(len(radii)):
        s = trap_properties(0, 1, radii[i], n_ps, beam, 1.0)
        U_1W[i] = s["U0"] / kT
        Pe_1W[i] = s["Pe"]

    depth = np.zeros((len(radii), len(powers)))
    peclet = np.zeros((len(radii), len(powers)))
    regime = np.zeros((len(radii), len(powers)))
    for i in range(len(radii)):
        for j in range(len(powers)):
            depth[i, j] = U_1W[i] * powers[j]
            peclet[i, j] = Pe_1W[i] * powers[j]
            if depth[i, j] < thr:
                regime[i, j] = 0      # not trapped
            elif peclet[i, j] < 1:
                regime[i, j] = 1      # trapped, no visible orbit
            else:
                regime[i, j] = 2      # trapped and orbiting
    a_valid = 0.5 / beam.k            # dipole approximation ok for ka < 0.5

    say(f"1. Regime map, polystyrene in LG_0^1, w0 = {beam.w0/um:.0f} um")
    for a_q in [20 * nm, 50 * nm, a_valid, 100 * nm]:
        i = np.argmin(abs(radii - a_q))
        say(f"   a = {radii[i]/nm:5.1f} nm: P for {thr:g} kBT = {thr/U_1W[i]*1e3:8.1f} mW, P for Pe = 1 = {1/Pe_1W[i]:8.2f} W")
    say(f"   dipole validity ka = 0.5 -> a = {a_valid/nm:.0f} nm. Inside the valid region, orbiting with Pe >= 1 "
        f"needs P >= {1/np.interp(a_valid, radii, Pe_1W):.2f} W")
    say()

    fig, ax = plt.subplots(figsize=(7.5, 5))
    pc = ax.pcolormesh(radii / nm, powers, regime.T, shading="auto")
    ax.contour(radii / nm, powers, depth.T, levels=[thr], colors="k")
    ax.contour(radii / nm, powers, peclet.T, levels=[1], colors="k", linestyles="--")
    ax.axvline(a_valid / nm, color="r", ls=":", label="ka = 0.5 (dipole limit)")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("particle radius (nm)")
    ax.set_ylabel("power (W)")
    ax.set_title(f"Regimes for polystyrene in LG_0^1\nsolid line: U0 = {thr:g} kT, dashed line: Pe = 1")
    ax.legend(loc="lower left")
    cb = fig.colorbar(pc, ax=ax, ticks=[0, 1, 2])
    cb.ax.set_yticklabels(["not trapped", "trapped,\nno orbit (Pe < 1)", "trapped and\norbiting (Pe > 1)"])
    save_fig(fig, folder, "fig1_regime_map.png")

    # ---------------- 2. scaling laws ----------------
    say("2. Scaling laws: d ln Q / d ln X measured numerically (factor 1.1 around the default) vs analytic")
    # for gold the torque has an absorption part (~ a^3, no lambda dependence) and a
    # scattering part (~ a^6 / lambda^3); f is the scattering fraction of the extinction
    alpha0, al_gold = polarizability(a_gold, n_gold, beam)
    s_ext, s_sca, s_abs = cross_sections(al_gold, beam)
    f_sca = s_sca / s_ext
    w0 = beam.w0
    lam = beam.wavelength
    s = slope(lambda a: trap_properties(0, 1, a, n_ps, beam, 1.0)["U0"], a_ps)
    say(f"   {'U0 vs a (PS)':32s} measured {s:+6.2f}   analytic 3")
    s = slope(lambda P: trap_properties(0, 1, a_ps, n_ps, beam, P)["U0"], 1.0)
    say(f"   {'U0 vs P (PS)':32s} measured {s:+6.2f}   analytic 1")
    s = slope(lambda w: trap_properties(0, 1, a_ps, n_ps, Beam(w), 1.0)["U0"], w0)
    say(f"   {'U0 vs w0 (PS)':32s} measured {s:+6.2f}   analytic -2")
    s = slope(lambda L: trap_properties(0, 1, a_ps, n_ps, Beam(w0, L), 1.0)["U0"], lam)
    say(f"   {'U0 vs lambda (PS, fixed n)':32s} measured {s:+6.2f}   analytic 0 (+ tiny radiative part)")
    s = slope(lambda a: trap_properties(0, 1, a, n_ps, beam, 1.0)["tau"], a_ps)
    say(f"   {'tau vs a (PS)':32s} measured {s:+6.2f}   analytic 6 (scattering)")
    s = slope(lambda a: trap_properties(0, 1, a, n_gold, beam, 1.0)["tau"], a_gold)
    say(f"   {'tau vs a (gold)':32s} measured {s:+6.2f}   analytic 3 + 3 f_sca = {3 + 3*f_sca:.2f}  (f_sca = {f_sca:.2f})")
    s = slope(lambda L: trap_properties(0, 1, a_ps, n_ps, Beam(w0, L), 1.0)["tau"], lam)
    say(f"   {'tau vs lambda (PS)':32s} measured {s:+6.2f}   analytic -3")
    s = slope(lambda L: trap_properties(0, 1, a_gold, n_gold, Beam(w0, L), 1.0)["tau"], lam)
    say(f"   {'tau vs lambda (gold, fixed eps)':32s} measured {s:+6.2f}   analytic -3 f_sca = {-3*f_sca:.2f}")
    s = slope(lambda w: trap_properties(0, 1, a_ps, n_ps, Beam(w), 1.0)["tau"], w0)
    say(f"   {'tau vs w0 (PS)':32s} measured {s:+6.2f}   analytic -2")
    s = slope(lambda w: trap_properties(0, 1, a_ps, n_ps, Beam(w), 1.0)["Om"], w0)
    say(f"   {'Omega vs w0 (PS)':32s} measured {s:+6.2f}   analytic -4")
    s = slope(lambda a: trap_properties(0, 1, a, n_ps, beam, 1.0)["Om"], a_ps)
    say(f"   {'Omega vs a (PS)':32s} measured {s:+6.2f}   analytic 5 (= 6 - 1 from drag)")
    say()

    # ---------------- 3. particle index (no figure) ----------------
    r_ps = trap_properties(0, 1, a_ps, 1.6, beam, 1.0)
    r_low = trap_properties(0, 1, a_ps, 1.0, beam, 1.0)
    r_high = trap_properties(0, 1, a_ps, 2.0, beam, 1.0)
    r_same = trap_properties(0, 1, a_ps, beam.n_m, beam, 1.0)
    say(f"3. Particle index at 1 W, a = {a_ps/nm:.0f} nm, LG_0^1:")
    say(f"   n_p = 1.00: U0 = {r_low['U0']/kT:.1f} kBT on the dark axis, Pe = {r_low['Pe']:.1e}")
    say(f"   n_p = n_m = {beam.n_m}: U0 = {r_same['U0']/kT:.1f} kBT (no trap)")
    say(f"   n_p = 1.60: U0 = {r_ps['U0']/kT:.1f} kBT on the ring, Pe = {r_ps['Pe']:.2f}")
    say(f"   n_p = 2.00: U0 = {r_high['U0']/kT:.1f} kBT on the ring, Pe = {r_high['Pe']:.2f}")
    say()

    # ---------------- 4. beam waist (no figure) ----------------
    say(f"4. Beam waist, polystyrene {a_ps/nm:.0f} nm, P = 1 W")
    for l in [1, 3]:
        r1 = trap_properties(0, l, a_ps, n_ps, Beam(1e-6), 1.0)
        r3 = trap_properties(0, l, a_ps, n_ps, Beam(3e-6), 1.0)
        say(f"   l = {l}: w0 = 1 um -> U0 = {r1['U0']/kT:.1f} kBT, Omega = {r1['Om']:.2f} rad/s;  "
            f"w0 = 3 um -> U0 = {r3['U0']/kT:.1f} kBT, Omega = {r3['Om']:.3f} rad/s")
    say()

    save_results(lines, folder, 5)
