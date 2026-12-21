# Stage 2: optical forces on a particle at the waist (z = 0)
#  - trap depth, position and stiffness for several materials and modes
#  - azimuthal (OAM) force, torque, orbital speed and Peclet number
#  - checks: Gaussian stiffness, torque = l P_ext / omega, sign flip with l
#  - axial force along the ring

import numpy as np
import matplotlib.pyplot as plt
from scipy.constants import epsilon_0, c

import config
from physics import Beam, ring_radius, polarizability, cross_sections, field_squared, forces, stokes_drag
from dynamics import kT, radial_table, find_trap, trap_depth
from tools import make_folder, save_fig, save_results, um, fN

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def trap_summary(p, l, a, alpha, beam, P):
    r = np.linspace(1e-9, config.S2_R_MAX, 3001)
    tab = radial_table(p, l, beam, P, alpha, r)
    U = tab["U"]
    Fphi = tab["Fphi"]
    res = {}
    res["Fphi_grad_max"] = np.abs(tab["Fphi_grad"]).max()

    i = find_trap(tab)
    if i is None:
        # no trap
        res["depth"] = 0
        return res

    r0 = r[i]
    depth = trap_depth(tab, i)
    dr = r[1] - r[0]
    if i > 0:
        kappa = (U[i + 1] - 2 * U[i] + U[i - 1]) / dr**2
    else:
        kappa = 2 * (U[1] - U[0]) / (r[1]**2 - r[0]**2)    # on the axis U = U0 + kappa r^2 / 2

    tau = r0 * Fphi[i]
    # torque from photon counting: tau = l P_ext / omega with P_ext = omega/2 Im(alpha) |E|^2
    P_ext = 0.5 * beam.omega * alpha.imag * field_squared(P, beam) * np.abs(tab["u"][i])**2
    if r0 > 2e-9:
        Omega = Fphi[i] / (stokes_drag(a) * r0)
    else:
        Omega = 0

    res["r0"] = r0
    res["depth"] = depth
    res["kappa"] = kappa
    res["Fphi"] = Fphi[i]
    res["tau"] = tau
    res["tau_photon"] = l * P_ext / beam.omega
    res["Omega"] = Omega
    res["Pe"] = tau / kT
    res["P10"] = P * 10 * kT / depth
    if tau > 0:
        res["P_Pe1"] = P * kT / tau
    else:
        res["P_Pe1"] = np.inf
    return res


def run():
    lines.clear()
    folder = make_folder(2)
    beam = Beam(config.S2_WAIST)
    P = config.S2_POWER

    say("Stage 2: optical forces in the focal plane")
    say(f"lambda0 = {beam.wavelength*1e9:.0f} nm, n_m = {beam.n_m}, w0 = {beam.w0/um:.2f} um, "
        f"zR = {beam.zR/um:.2f} um, P = {P*1e3:.0f} mW, T = {config.TEMPERATURE:.0f} K")
    say()

    # ---------------- particles ----------------
    say("Particles (alpha in units of 4 pi eps0 n_m^2 a^3, i.e. the Clausius-Mossotti factor K):")
    radius = {}
    alpha = {}
    for name in config.MATERIALS:
        n_p = config.MATERIALS[name]
        if name == "gold":
            a = config.RADIUS_GOLD
        else:
            a = config.RADIUS_DIELECTRIC
        al0, al = polarizability(a, n_p, beam)
        s_ext, s_sca, s_abs = cross_sections(al, beam)
        norm = 4 * np.pi * epsilon_0 * beam.n_m**2 * a**3
        radius[name] = a
        alpha[name] = al
        say(f"  {name:20s} a = {a*1e9:4.0f} nm, ka = {beam.k*a:.2f}, |m|ka = {abs(n_p/beam.n_m)*beam.k*a:.2f}, "
            f"alpha/norm = {al.real/norm:+.4f} {al.imag/norm:+.2e}i, "
            f"sigma_sca = {s_sca:.2e} m^2, sigma_abs = {s_abs:.2e} m^2")
    say()

    # ---------------- main table ----------------
    say("Transverse trap at the waist (z = 0).  r0 = position of the potential minimum")
    say(f"  {'particle':20s} {'mode':>7} {'r0 (um)':>8} {'U0/kT':>7} {'P for 10kT':>11} "
        f"{'kappa (pN/um)':>13} {'F_phi (fN)':>11} {'tau/kT = Pe':>12} {'Omega (rad/s)':>13} {'P for Pe=1':>11}")
    table = {}
    for name in config.MATERIALS:
        for (p, l) in config.S2_MODES:
            s = trap_summary(p, l, radius[name], alpha[name], beam, P)
            table[(name, p, l)] = s
            if s["depth"] == 0:
                say(f"  {name:20s} LG_{p}^{l:<2d}  repelled everywhere: no transverse trap")
                continue
            text = (f"  {name:20s} LG_{p}^{l:<2d} {s['r0']/um:8.3f} {s['depth']/kT:7.2f} "
                    f"{s['P10']*1e3:8.0f} mW {s['kappa']*1e6:13.4f} {s['Fphi']/fN:11.4f} "
                    f"{s['Pe']:12.4f} {s['Omega']:13.4f} ")
            if s["Pe"] > 1e-3:
                text += f"{s['P_Pe1']:9.1f} W"
            else:
                text += f"{'-':>11}"
            say(text)
        say()

    # ---------------- checks ----------------
    say("Validations")
    s = table[("polystyrene", 0, 0)]
    U0 = s["depth"]
    k_formula = 4 * U0 / beam.w0**2
    say(f"  Gaussian stiffness: numerical {s['kappa']*1e6:.5f} pN/um vs 4U0/w0^2 = {k_formula*1e6:.5f} pN/um "
        f"(rel. diff {s['kappa']/k_formula-1:+.1e})")
    a = radius["polystyrene"]
    K = alpha["polystyrene"].real / (4 * np.pi * epsilon_0 * beam.n_m**2 * a**3)
    I0 = 2 * P / (np.pi * beam.w0**2)
    U0_formula = 2 * np.pi * beam.n_m * a**3 * K * I0 / c
    say(f"  Gaussian depth: numerical {U0/kT:.3f} kT vs (2 pi n_m a^3 Re K / c) I0 = {U0_formula/kT:.3f} kT")
    for name in ["polystyrene", "gold"]:
        for l in [1, 2, 3]:
            s = table[(name, 0, l)]
            say(f"  {name:11s} l = {l}: r0 F_phi = {s['tau']:.4e} N m,  l P_ext/omega = {s['tau_photon']:.4e} N m "
                f"(rel. diff {s['tau']/s['tau_photon']-1:+.1e});  r0 / (w0 sqrt(l/2)) = "
                f"{s['r0']/ring_radius(l, beam.w0):.4f}")
    say(f"  l = 0: F_phi = {table[('polystyrene', 0, 0)]['Fphi']:.1e} N (should be 0)")
    sp = trap_summary(0, 2, radius["polystyrene"], alpha["polystyrene"], beam, P)
    sm = trap_summary(0, -2, radius["polystyrene"], alpha["polystyrene"], beam, P)
    say(f"  sign flip: F_phi(l=+2) = {sp['Fphi']/fN:+.4f} fN, F_phi(l=-2) = {sm['Fphi']/fN:+.4f} fN")
    say(f"  gradient force has no azimuthal part: max |F_phi,grad| = {sp['Fphi_grad_max']:.1e} N")
    say()

    # ---------------- figure 1: radial potential ----------------
    r = np.linspace(1e-9, config.S2_R_MAX, 3001)
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for l in [0, 1, 2, 3]:
        t1 = radial_table(0, l, beam, P, alpha["polystyrene"], r)
        t2 = radial_table(0, l, beam, P, alpha["low-index (n = 1.0)"], r)
        ax[0].plot(r / um, t1["U"] / kT, label=f"l = {l}")
        ax[1].plot(r / um, t2["U"] / kT, label=f"l = {l}")
    ax[0].set_title("polystyrene (m > 1)")
    ax[1].set_title("low-index particle (m < 1)")
    for i in range(2):
        ax[i].set_xlabel("r (um)")
        ax[i].set_ylabel("U / kT")
        ax[i].legend()
    save_fig(fig, folder, "fig1_radial_potentials.png")

    names = ["polystyrene", "gold"]

    # ---------------- figure 2: torque and Omega vs l ----------------
    # (a) fixed waist, (b) waist changed so the ring radius stays the same
    ls = np.arange(1, 7)
    r_ring = ring_radius(3, beam.w0)
    fixed_w = []
    fixed_r = []
    for l in ls:
        fixed_w.append(trap_summary(0, l, radius["polystyrene"], alpha["polystyrene"], beam, P))
        b2 = Beam(r_ring * np.sqrt(2 / l))
        fixed_r.append(trap_summary(0, l, radius["polystyrene"], alpha["polystyrene"], b2, P))

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].plot(ls, [s["Pe"] for s in fixed_w], "o-", label="fixed waist")
    ax[0].plot(ls, [s["Pe"] for s in fixed_r], "s-", label="fixed ring radius")
    ax[0].set_ylabel("torque / kT (Peclet number)")
    ax[1].plot(ls, [s["Omega"] for s in fixed_w], "o-", label="fixed waist")
    ax[1].plot(ls, [s["Omega"] for s in fixed_r], "s-", label="fixed ring radius")
    ax[1].set_ylabel("Omega (rad/s)")
    for i in range(2):
        ax[i].set_xlabel("l")
        ax[i].legend()
    fig.suptitle(f"OAM transfer to polystyrene, P = {P*1e3:.0f} mW")
    save_fig(fig, folder, "fig2_torque_and_omega_vs_l.png")

    say("Torque and orbital speed vs l (polystyrene, p = 0):")
    say(f"  {'l':>2} | fixed w0: {'r0 um':>6} {'Pe':>7} {'Omega':>8} | fixed ring: {'w0 um':>6} {'Pe':>7} {'Omega':>8}")
    for i in range(len(ls)):
        l = ls[i]
        s1 = fixed_w[i]
        s2 = fixed_r[i]
        say(f"  {l:2d} |           {s1['r0']/um:6.3f} {s1['Pe']:7.4f} {s1['Omega']:8.4f} |"
            f"             {r_ring*np.sqrt(2/l)/um:6.3f} {s2['Pe']:7.4f} {s2['Omega']:8.4f}")
    say()

    # ---------------- axial force on the ring (no figure) ----------------
    say("Axial force balance (following the ring radius r(z) = r0 w(z)/w0, or the axis for l = 0)")
    zz = np.linspace(-2, 4, 601) * beam.zR
    for name in names:
        for l in [0, 1, 3]:
            rr = ring_radius(l, beam.w(zz)) + 1e-12
            Fz = np.zeros(len(zz))
            for j in range(len(zz)):
                F_grad, F_nc, U, u = forces(np.array([rr[j]]), np.array([0.0]), zz[j], 0, l, beam, P, alpha[name])
                Fz[j] = F_grad[2][0] + F_nc[2][0]
            # stable point: Fz goes from + to -
            idx = np.where((Fz[:-1] > 0) & (Fz[1:] <= 0))[0]
            if len(idx) > 0:
                j = idx[0]
                zeq = zz[j] - Fz[j] * (zz[j + 1] - zz[j]) / (Fz[j + 1] - Fz[j])
                say(f"  {name:11s} l = {l}: stable axial equilibrium at z = {zeq/beam.zR:+.3f} zR "
                    f"({zeq/um:+.2f} um), max restoring force {-Fz.min()/fN:.2f} fN")
            else:
                say(f"  {name:11s} l = {l}: NO axial equilibrium; net push along +z, min Fz = {Fz.min()/fN:.2f} fN")
    say()

    save_results(lines, folder, 2)
