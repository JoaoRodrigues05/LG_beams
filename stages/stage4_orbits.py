# Stage 4: OAM transfer - orbital motion of particles trapped on the LG ring
#  A. scan of l at fixed waist: simulated orbital speed vs prediction
#  B. scan of l at fixed ring radius
#  C. single particles at higher power (higher Peclet number)
#  D. gold particle, and spin from circular polarization

import numpy as np
import matplotlib.pyplot as plt

import config
from physics import Beam, ring_radius, peak_intensity, polarizability, cross_sections, stokes_drag
from dynamics import *
from tools import make_folder, save_fig, save_results, um

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def run_ring(p, l, beam, P, a, n_p, rng, N=config.S4_PARTICLES, t_sim=config.S4_TIME, dt=config.S4_DT, rec=100):
    # simulates N particles that start on the ring and returns the results in a dict
    alpha0, alpha = polarizability(a, n_p, beam)
    gamma = stokes_drag(a)
    D = kT / gamma
    tab = radial_table(p, l, beam, P, alpha)
    i0 = find_trap(tab)
    r0 = tab["r"][i0]

    th0 = rng.uniform(0, 2 * np.pi, N)
    if r0 > 0:
        x0 = r0 * np.cos(th0)
        y0 = r0 * np.sin(th0)
    else:
        x0 = np.zeros(N)
        y0 = np.zeros(N)
    # particles that leave the trap are stopped and not used in the averages
    r_esc = escape_radius(tab, i0)
    t, X, Y, TH, esc = simulate(tab, gamma, dt, int(t_sim / dt), x0, y0, rng, record_every=rec, r_escape=r_esc)
    stayed = esc == np.inf
    n_stayed = np.sum(stayed)

    angle = TH[:, stayed] - TH[0, stayed]
    Om_i = angle[-1] / t[-1]          # mean angular speed of each particle
    if r0 > 0:
        Om = Om_i.mean()
        Om_err = Om_i.std(ddof=1) / np.sqrt(n_stayed)
        Dth = np.var(angle[-1] - Om * t[-1], ddof=1) / (2 * t[-1])
    else:
        # on the axis (l = 0) the angle has no meaning
        Om = np.nan
        Om_err = np.nan
        Dth = np.nan

    # predictions averaged over the Boltzmann distribution (r = 0 is skipped)
    r = tab["r"][1:]
    w = boltzmann_weights(tab, i0)[1:]
    w = w / np.trapezoid(w, r)
    Om_pred = np.trapezoid(w * tab["Fphi"][1:] / (gamma * r), r)
    if r0 > 0:
        Om_point = tab["Fphi"][i0] / (gamma * r0)
        Dth_pred = np.trapezoid(w * D / r**2, r)
    else:
        Om_point = 0
        Dth_pred = np.nan
    if Om_pred != 0:
        t_star = 2 * Dth_pred / Om_pred**2
    else:
        t_star = np.inf

    res = {}
    res["r0"] = r0
    res["escaped"] = N - n_stayed
    res["U0"] = trap_depth(tab, i0)
    res["Pe"] = r0 * tab["Fphi"][i0] / kT
    res["Om"] = Om
    res["Om_err"] = Om_err
    res["Om_pred"] = Om_pred
    res["Om_point"] = Om_point
    res["Dth"] = Dth
    res["Dth_pred"] = Dth_pred
    res["t_star"] = t_star
    res["t"] = t
    res["angle"] = angle
    return res


def run():
    lines.clear()
    folder = make_folder(4)
    rng = np.random.default_rng(config.S4_SEED)
    beam = Beam(config.DYN_WAIST)
    P = config.S4_POWER
    a = config.RADIUS_DIELECTRIC
    n_ps = config.MATERIALS["polystyrene"]

    say(f"Stage 4: OAM transfer and orbital motion (2D, z = 0), P = {P:g} W, w0 = {beam.w0/um:.0f} um, "
        f"{a*1e9:.0f} nm polystyrene")
    say()

    # ---------------- A. fixed waist ----------------
    say(f"A. Fixed waist w0 = {beam.w0/um:.0f} um. Omega in rad/s; t* = time for one particle's drift to beat diffusion")
    say(f"  {'l':>3} {'r0 um':>6} {'U0/kT':>6} {'Pe':>6} {'Omega sim':>16} {'Omega pred':>10} {'(point)':>8} "
        f"{'D_th sim':>9} {'D_th pred':>9} {'t* (s)':>8} {'escaped':>8}")
    resA = {}
    for l in config.S4_L_VALUES:
        R = run_ring(0, l, beam, P, a, n_ps, rng)
        resA[l] = R
        if np.isfinite(R["t_star"]):
            ts = f"{R['t_star']:8.1f}"
        else:
            ts = f"{'-':>8}"
        if R["r0"] > 0:
            om = f"{R['Om']:8.4f} ± {R['Om_err']:.4f}"
            dth = f"{R['Dth']:9.3f}"
        else:
            om = f"{'-':>17}"
            dth = f"{'-':>9}"
        say(f"  {l:3d} {R['r0']/um:6.3f} {R['U0']/kT:6.1f} {R['Pe']:6.3f} {om} "
            f"{R['Om_pred']:10.4f} {R['Om_point']:8.4f} {dth} {R['Dth_pred']:9.3f} {ts} {R['escaped']:4d}/{config.S4_PARTICLES}")
    say()

    # ---------------- B. fixed ring radius ----------------
    r_ring = ring_radius(config.S4_FIXED_RING_FROM_L, beam.w0)
    say(f"B. Fixed ring radius {r_ring/um:.3f} um (w0 = r_ring sqrt(2/l)), P = {P:g} W")
    resB = {}
    for l in config.S4_FIXED_RING_L_VALUES:
        b2 = Beam(r_ring * np.sqrt(2 / l))
        R = run_ring(0, l, b2, P, a, n_ps, rng)
        resB[l] = R
        say(f"  l = {l}: w0 = {b2.w0/um:.3f} um, U0 = {R['U0']/kT:5.1f} kBT, Pe = {R['Pe']:.3f}, "
            f"Omega sim = {R['Om']:.4f} ± {R['Om_err']:.4f}, pred = {R['Om_pred']:.4f} rad/s, t* = {R['t_star']:.1f} s, "
            f"escaped {R['escaped']}/{config.S4_PARTICLES}")
    say()

    # figure 1: Omega and t* vs l
    lA = list(resA.keys())
    lB = list(resB.keys())
    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].errorbar(lA, [resA[l]["Om"] for l in lA], yerr=[resA[l]["Om_err"] for l in lA], fmt="bo",
                   capsize=3, label="simulation, fixed waist")
    ax[0].plot(lA, [resA[l]["Om_pred"] for l in lA], "b-", label="prediction")
    ax[0].errorbar(lB, [resB[l]["Om"] for l in lB], yerr=[resB[l]["Om_err"] for l in lB], fmt="rs",
                   capsize=3, label="simulation, fixed ring")
    ax[0].plot(lB, [resB[l]["Om_pred"] for l in lB], "r-")
    ax[0].set_xlabel("l")
    ax[0].set_ylabel("Omega (rad/s)")
    ax[0].legend()
    l_pos = [l for l in lA if l > 0]
    ax[1].semilogy(l_pos, [resA[l]["t_star"] for l in l_pos], "bo-", label="fixed waist")
    ax[1].semilogy(lB, [resB[l]["t_star"] for l in lB], "rs-", label="fixed ring")
    ax[1].set_xlabel("l")
    ax[1].set_ylabel("t* = 2 D_theta / Omega^2 (s)")
    ax[1].legend()
    save_fig(fig, folder, "fig1_omega_vs_l.png")

    # ---------------- C. higher power ----------------
    say("C. Single-particle traces, LG_0^1, as power (and Pe) grows -- powers above 1 W are illustrative only")
    powers = config.S4_PECLET_POWERS
    fig, ax = plt.subplots(1, len(powers), figsize=(13, 4))
    for k in range(len(powers)):
        Pk = powers[k]
        # smaller time step at higher power because the forces are bigger
        R = run_ring(0, 1, beam, Pk, a, n_ps, rng, N=6, t_sim=5.0, dt=config.S4_DT / Pk, rec=int(100 * Pk))
        say(f"  P = {Pk:4.0f} W: Pe = {R['Pe']:.2f}, Omega sim = {R['Om']:.2f} ± {R['Om_err']:.2f}, "
            f"pred = {R['Om_pred']:.2f} rad/s, U0 = {R['U0']/kT:.0f} kBT")
        for j in range(R["angle"].shape[1]):
            ax[k].plot(R["t"], R["angle"][:, j] / (2 * np.pi), lw=0.8)
        ax[k].plot(R["t"], R["Om_pred"] * R["t"] / (2 * np.pi), "k--", label="Omega t")
        ax[k].set_title(f"P = {Pk:.0f} W, Pe = {R['Pe']:.2f}")
        ax[k].set_xlabel("time (s)")
        ax[k].set_ylabel("angle (turns)")
        ax[k].legend()
    fig.suptitle("Six single particles on the LG_0^1 ring")
    fig.tight_layout()
    save_fig(fig, folder, "fig2_single_particles_vs_peclet.png")
    say()

    # ---------------- D. gold and spin ----------------
    a_g = config.RADIUS_GOLD
    n_gold = config.MATERIALS["gold"]
    say(f"D. Absorbing particle: gold a = {a_g*1e9:.0f} nm, LG_0^1, P = {P:g} W")
    Rg = run_ring(0, 1, beam, P, a_g, n_gold, rng)
    say(f"  gold: U0 = {Rg['U0']/kT:.1f} kBT, Pe = {Rg['Pe']:.3f}, Omega sim = {Rg['Om']:.3f} ± {Rg['Om_err']:.3f}, "
        f"pred = {Rg['Om_pred']:.3f} rad/s, t* = {Rg['t_star']:.1f} s  (polystyrene {a*1e9:.0f} nm: Omega = "
        f"{resA[1]['Om']:.3f}, t* = {resA[1]['t_star']:.1f} s)")

    # spin with circular polarization (sigma = +1): only the absorbed light gives spin to the sphere
    alpha0, alg = polarizability(a_g, n_gold, beam)
    s_ext, s_sca, s_abs = cross_sections(alg, beam)
    I_ring = peak_intensity(1, beam.w0, P)
    tau_spin = s_abs * I_ring / beam.omega
    gamma_rot = 8 * np.pi * config.VISCOSITY * a_g**3
    Om_spin = tau_spin / gamma_rot
    D_rot = kT / gamma_rot
    P_abs = s_abs * I_ring
    dT = P_abs / (4 * np.pi * 0.6 * a_g)     # heating of a sphere in water, k_water = 0.6 W/(m K)
    say("  SPIN (circular polarization, sigma = +1) of the same gold sphere sitting on the ring:")
    say(f"    sigma_abs = {s_abs:.2e} m^2, I_ring = {I_ring:.2e} W/m^2, tau_spin = sigma P_abs/omega = {tau_spin:.2e} N m")
    say(f"    rotational drag 8 pi eta a^3 = {gamma_rot:.2e} N m s -> spin rate = {Om_spin:.0f} rad/s "
        f"= {Om_spin/(2*np.pi):.0f} Hz; spin Peclet tau/kBT = {tau_spin/kT:.3f}")
    say(f"    (orbital torque on the same particle: {Rg['Pe']*kT:.2e} N m; orbit speed {Rg['Om']:.2f} rad/s)")
    say(f"    rotational diffusion D_r = {D_rot:.2e} rad^2/s -> spin beats rotational noise after t* = 2 D_r/Om^2 = "
        f"{2*D_rot/Om_spin**2*1e3:.2f} ms  (tau/kBT alone understates this: the drag is tiny)")
    say(f"    heating: absorbed power {P_abs*1e6:.2f} uW -> surface temperature rise ~ {dT:.0f} K (not in the model)")
    say("    a sphere looks the same at every rotation angle, so this spin is not visible in images;")
    say("    experiments use birefringent or non-spherical particles to see it.")
    say("    polystyrene: no absorption in this model -> no spin torque from SAM, whatever sigma is.")

    save_results(lines, folder, 4)
