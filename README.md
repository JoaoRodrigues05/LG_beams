# LG beams: optical trapping and OAM transfer (Python)

Requires numpy (2.0 or newer), scipy and matplotlib.

## How to use

1. Set the parameters in **`config.py`**. It is the only file you need to edit.
2. Run **`main.py`** from this folder:

```
python main.py          # runs the stages listed in STAGES_TO_RUN in config.py
python main.py 3        # runs only stage 3
python main.py 1 2      # runs stages 1 and 2
```

Each stage writes its figures and a `stageN_results.txt` file to `results/stageN/`.

## Files

| File | What it contains |
| --- | --- |
| `config.py` | **all inputs**: wavelength, medium, temperature, particles, waists, powers, modes, grids, time steps, seeds, which stages to run |
| `main.py` | **the only file to run** |
| `physics.py` | LG beam formula, measurements on a sampled beam, FFT propagation, polarizability and optical forces |
| `dynamics.py` | radial force table, trap finding, Brownian (Euler-Maruyama) simulation, exact mean first-passage time |
| `tools.py` | output folder, saving figures and the results file |
| `stages/stage1_beams.py` | mode checks, FFT propagation, Gouy phase, paraxial error (~1 min) |
| `stages/stage2_forces.py` | trap depth, stiffness, OAM torque for several materials and modes, axial balance (~5 s) |
| `stages/stage3_trapping.py` | equipartition, power spectrum, Boltzmann check, escape times and trap stability (~3 min) |
| `stages/stage4_orbits.py` | orbital motion vs l, fixed waist vs fixed ring, Peclet number, gold, spin estimate (~4 min) |
| `stages/stage5_parameters.py` | regime map (radius x power), scaling laws, effect of index and waist (~2 s) |

## Figures (10 in total, sized for a short report)

| Figure | Shows |
| --- | --- |
| `stage1/fig1_modes.png` | intensity and phase of LG_0^0, LG_0^1, LG_0^3, LG_1^1 |
| `stage1/fig2_width_and_gouy.png` | beam width and Gouy phase vs z, analytic vs FFT propagation |
| `stage2/fig1_radial_potentials.png` | trapping potential U(r) for high- and low-index particles |
| `stage2/fig2_torque_and_omega_vs_l.png` | torque and orbital speed vs l, fixed waist vs fixed ring |
| `stage3/fig1_gaussian_trap_validation.png` | equipartition histogram and power spectrum |
| `stage3/fig2_trapping_stability.png` | fraction trapped and mean escape time vs trap depth |
| `stage3/fig3_example_trajectories.png` | one particle's path in a shallow (2 kT) and a deep (10 kT) ring trap |
| `stage4/fig1_omega_vs_l.png` | simulated vs predicted orbital speed, and time t* for the orbit to beat noise |
| `stage4/fig2_single_particles_vs_peclet.png` | single-particle orbits at increasing Peclet number |
| `stage5/fig1_regime_map.png` | not trapped / trapped / trapped and orbiting, vs particle radius and power |

Everything else (checks, tables, sweeps) is printed in each `stageN_results.txt`.

`old_version/` holds the previous code (one script per stage) and its outputs, for comparison.

Theory, modelling choices and all results are written up in the project summary (`summary/`).
