# Stage 3: Brownian dynamics of a polystyrene particle at the waist
#  A. Gaussian trap: equipartition and power spectrum (Lorentzian)
#  B. ring traps: radial histogram vs Boltzmann distribution
#  C. trapping stability vs trap depth, compared with the exact mean escape time

import numpy as np
import matplotlib.pyplot as plt
from scipy.signal import welch
from scipy.optimize import curve_fit

import config
from physics import Beam, polarizability, stokes_drag
from dynamics import *
from tools import make_folder, save_fig, save_results, um

lines = []


def say(s=""):
    print(s)
    lines.append(s)


def lorentzian(f, D, fc):
    return D / (np.pi**2 * (fc**2 + f**2))


def table_for_depth(p, l, beam, alpha, depth):
    # U0 is proportional to P, so we find the power that gives the wanted depth (in kT)
    U0_1W = -radial_table(p, l, beam, 1.0, alpha)["U"].min()
    P = depth * kT / U0_1W
    return radial_table(p, l, beam, P, alpha), P


def run():
    lines.clear()
    folder = make_folder(3)
    rng = np.random.default_rng(config.S3_SEED)
    beam = Beam(config.DYN_WAIST)
    a = config.RADIUS_DIELECTRIC
    alpha0, alpha = polarizability(a, config.MATERIALS["polystyrene"], beam)
    gamma = stokes_drag(a)
    D = kT / gamma

    say(f"Stage 3: Brownian dynamics, {a*1e9:.0f} nm polystyrene in water, w0 = {beam.w0/um:.0f} um, "
        f"lambda0 = {beam.wavelength*1e9:.0f} nm")
    say(f"gamma = {gamma:.3e} kg/s, D = {D*1e12:.3f} um^2/s")
    say()

    # ---------------- A. Gaussian trap ----------------
    P = config.S3_GAUSS_POWER
    dt = config.S3_GAUSS_DT
    N = config.S3_GAUSS_PARTICLES
    tab = radial_table(0, 0, beam, P, alpha)
    U0 = -tab["U"][0]
    kappa = 4 * U0 / beam.w0**2
    fc = kappa / (2 * np.pi * gamma)

    t, X, Y, TH, esc = simulate(tab, gamma, dt, config.S3_GAUSS_STEPS, np.zeros(N), np.zeros(N), rng)
    x = X[int(0.05 / dt):]     # remove the first 50 ms
    var_sim = x.var()
    # exact <x^2> with the real (not harmonic) potential
    r = tab["r"]
    w = r * np.exp(-(tab["U"] - tab["U"].min()) / kT)
    var_exact = 0.5 * np.trapezoid(r**2 * w, r) / np.trapezoid(w, r)

    say(f"A. Gaussian trap, P = {P:g} W")
    say(f"  U0 = {U0/kT:.1f} kBT, kappa = 4U0/w0^2 = {kappa*1e6:.4f} pN/um, f_c(theory) = {fc:.1f} Hz")
    say(f"  <x^2> simulated = {var_sim*1e18:.1f} nm^2,  kBT/kappa = {kT/kappa*1e18:.1f} nm^2 "
        f"(ratio {var_sim/(kT/kappa):.3f}),  exact Boltzmann (anharmonic) = {var_exact*1e18:.1f} nm^2 "
        f"(ratio {var_sim/var_exact:.3f})")

    f, S = welch(x, fs=1 / dt, nperseg=2**14, axis=0)
    S = S.mean(axis=1)
    band = (f > 1) & (f < 5000)
    popt, pcov = curve_fit(lorentzian, f[band], S[band], p0=[D, fc], sigma=S[band])
    D_fit, fc_fit = popt
    say(f"  PSD fit: f_c = {fc_fit:.1f} Hz (theory {fc:.1f}, rel. diff {fc_fit/fc-1:+.3f}); "
        f"D = {D_fit*1e12:.3f} um^2/s (theory {D*1e12:.3f}, rel. diff {D_fit/D-1:+.3f})")
    say()

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    ax[0].hist(x.flatten() * 1e9, bins=80, density=True, label="simulation")
    xs = np.linspace(x.min(), x.max(), 300)
    ax[0].plot(xs * 1e9, np.exp(-xs**2 / (2 * kT / kappa)) / np.sqrt(2 * np.pi * kT / kappa) * 1e-9,
               label="Gaussian with variance kT/kappa")
    ax[0].set_xlabel("x (nm)")
    ax[0].set_ylabel("probability density (1/nm)")
    ax[0].legend()
    ax[1].loglog(f[1:], S[1:] * 1e18, label="simulation")
    ax[1].loglog(f[1:], lorentzian(f[1:], D, fc) * 1e18, label=f"Lorentzian, fc = {fc:.0f} Hz")
    ax[1].set_xlabel("frequency (Hz)")
    ax[1].set_ylabel("PSD (nm^2/Hz)")
    ax[1].legend()
    fig.suptitle(f"Gaussian trap, P = {P:g} W")
    save_fig(fig, folder, "fig1_gaussian_trap_validation.png")

    # ---------------- B. ring traps ----------------
    P = config.S3_RING_POWER
    say(f"B. Ring traps at P = {P:g} W: simulated radial distribution vs Boltzmann r exp(-U/kBT)")
    for (p, l) in config.S3_RING_MODES:
        tab = radial_table(p, l, beam, P, alpha)
        i0 = find_trap(tab)
        r0 = tab["r"][i0]
        th0 = rng.uniform(0, 2 * np.pi, N)
        t, X, Y, TH, esc = simulate(tab, gamma, config.S3_DT, 100000, r0 * np.cos(th0), r0 * np.sin(th0),
                                    rng, record_every=10)
        r_sim = np.sqrt(X[50:]**2 + Y[50:]**2).flatten()

        r = tab["r"]
        w = boltzmann_weights(tab, i0)
        mean_b = np.trapezoid(r * w, r)
        std_b = np.sqrt(np.trapezoid((r - mean_b)**2 * w, r))
        say(f"  LG_{p}^{l}: <r> sim = {r_sim.mean()/um:.4f} um vs Boltzmann {mean_b/um:.4f} um; "
            f"std sim = {r_sim.std()*1e9:.1f} nm vs {std_b*1e9:.1f} nm; ring at {r0/um:.3f} um")
    say()

    # ---------------- C. stability ----------------
    Npart = config.S3_STABILITY_PARTICLES
    t_max = config.S3_STABILITY_TIME
    dt = config.S3_DT
    say(f"C. Trapping stability: N = {Npart} particles started at the minimum, followed for {t_max:g} s")
    say(f"   escape = crossing the radius where U has recovered to {config.ESCAPE_FRACTION*100:g} % of its minimum")

    fig, ax = plt.subplots(1, 2, figsize=(10, 4))
    for (p, l) in config.S3_STABILITY_MODES:
        depths = config.S3_STABILITY_DEPTHS
        frac = []
        t_sim = []
        for depth in depths:
            tab, Pd = table_for_depth(p, l, beam, alpha, depth)
            i0 = find_trap(tab)
            r0 = tab["r"][i0]
            r_esc = escape_radius(tab, i0)
            th0 = rng.uniform(0, 2 * np.pi, Npart)
            t, X, Y, TH, esc = simulate(tab, gamma, dt, int(t_max / dt), r0 * np.cos(th0), r0 * np.sin(th0),
                                        rng, record_every=10**9, r_escape=r_esc)
            frac1 = np.mean(esc > 1.0)
            not_escaped = np.mean(esc == np.inf)
            # mean escape time only if (almost) all escaped, the others count as t_max
            if not_escaped <= 0.02:
                esc[esc == np.inf] = t_max
                mean_sim = esc.mean()
            else:
                mean_sim = np.nan
            mfpt = mean_first_passage_time(tab, gamma, r0, r_esc)
            frac.append(frac1)
            t_sim.append(mean_sim)
            if np.isnan(mean_sim):
                text = "    n/a   "
            else:
                text = f"{mean_sim*1e3:7.1f} ms"
            say(f"  LG_{p}^{l}: U0 = {depth:.1f} kBT (P = {Pd*1e3:6.1f} mW): trapped after 1 s = {frac1*100:5.1f} %, "
                f"mean escape time sim = {text}, exact MFPT = {mfpt*1e3:7.1f} ms")

        # exact MFPT for more depths
        d_fine = np.linspace(1, 12, 45)
        t_exact = np.zeros(len(d_fine))
        for j in range(len(d_fine)):
            tab, Pd = table_for_depth(p, l, beam, alpha, d_fine[j])
            i0 = find_trap(tab)
            t_exact[j] = mean_first_passage_time(tab, gamma, tab["r"][i0], escape_radius(tab, i0))
        deep = d_fine >= 8
        slope = np.polyfit(d_fine[deep], np.log(t_exact[deep]), 1)[0]
        say(f"  LG_{p}^{l}: Arrhenius slope d ln(MFPT)/d(U0/kBT) from the exact formula, 8-12 kBT: {slope:.2f} "
            f"(Kramers limit: 1); 10 kBT -> MFPT = {np.interp(10, d_fine, t_exact):.1f} s")

        ax[0].plot(depths, np.array(frac) * 100, "o-", label=f"p={p}, l={l}")
        line, = ax[1].semilogy(d_fine, t_exact, label=f"p={p}, l={l} exact")
        ax[1].semilogy(depths, t_sim, "o", color=line.get_color())
    say()
    ax[0].set_xlabel("trap depth U0 / kT")
    ax[0].set_ylabel("still trapped after 1 s (%)")
    ax[0].legend()
    ax[1].set_xlabel("trap depth U0 / kT")
    ax[1].set_ylabel("mean escape time (s)")
    ax[1].set_title("lines: exact, dots: simulation")
    ax[1].legend()
    save_fig(fig, folder, "fig2_trapping_stability.png")

    # ---------------- figure 3: example trajectories ----------------
    # one particle in a shallow (2 kT) and in a deep (10 kT) LG_0^1 trap
    fig, ax = plt.subplots(1, 2, figsize=(10, 5))
    depths = [2.0, 10.0]
    n_steps = 25000
    for k in range(2):
        tab, Pd = table_for_depth(0, 1, beam, alpha, depths[k])
        r0 = tab["r"][find_trap(tab)]
        t, X, Y, TH, esc = simulate(tab, gamma, config.S3_DT, n_steps, np.array([r0]), np.array([0.0]), rng)
        ax[k].plot(X[:, 0] / um, Y[:, 0] / um, lw=0.4)
        phi = np.linspace(0, 2 * np.pi, 200)
        ax[k].plot(r0 * np.cos(phi) / um, r0 * np.sin(phi) / um, "r--", label="intensity ring")
        ax[k].set_aspect("equal")
        ax[k].set_title(f"LG_0^1, U0 = {depths[k]:.0f} kT (P = {Pd*1e3:.0f} mW), {n_steps*config.S3_DT:g} s")
        ax[k].set_xlabel("x (um)")
        ax[k].set_ylabel("y (um)")
        ax[k].legend()
    save_fig(fig, folder, "fig3_example_trajectories.png")

    save_results(lines, folder, 3)
