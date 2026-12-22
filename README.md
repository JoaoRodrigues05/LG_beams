# LG beams: optical trapping and rotation

Simulation of a small particle in water, trapped and rotated by a Laguerre-Gaussian beam. It compares two materials, glass and sapphire. Needs numpy (2.0 or newer), scipy and matplotlib.

## How to use

1. Change the inputs in `config.py`. The materials are in `MATERIALS` (name and refractive index).
2. Run `python main.py` for everything (about 8 minutes) or `python main.py 3` for one stage.

The figures and a text file with the numbers go to `results/stageN/`.

## Files

| File | What it contains |
| --- | --- |
| `config.py` | all the inputs |
| `main.py` | runs the stages |
| `physics.py` | LG beam, FFT propagation, optical forces |
| `dynamics.py` | trap, Boltzmann distribution, Brownian simulation |
| `tools.py` | saves figures and results |
| `stages/` | the five stages |

## Figures

| Figure | Shows |
| --- | --- |
| `stage1/fig1_modes.png` | intensity and phase of four modes |
| `stage1/fig2_propagation.png` | beam width and Gouy phase, formula and FFT |
| `stage2/fig1_potential.png` | trapping potential of each material |
| `stage2/fig2_torque_and_speed.png` | torque and angular speed vs l |
| `stage3/fig1_boltzmann.png` | simulation compared with the Boltzmann distribution |
| `stage3/fig2_stability.png` | particles still trapped after 1 s vs power |
| `stage3/fig3_paths.png` | path of one particle of each material |
| `stage4/fig1_speed_vs_l.png` | simulated and predicted angular speed vs l |
| `stage4/fig2_angle_vs_time.png` | turns of six particles vs time |
| `stage5/fig1_map.png` | radius and power needed to trap and rotate |
