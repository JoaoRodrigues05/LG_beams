# config.py
# All the parameters of the project are here.
# Change them here and then run main.py
# Units are SI (m, W, K, s)

import numpy as np

# which stages to run
STAGES_TO_RUN = [1, 2, 3, 4, 5]
RESULTS_FOLDER = "results"

# light and medium
WAVELENGTH = 1064e-9      # vacuum wavelength
N_MEDIUM = 1.33           # water
TEMPERATURE = 295.0
VISCOSITY = 0.95e-3       # water viscosity (Pa s)

# refractive index of the particles at 1064 nm
MATERIALS = {
    "polystyrene": 1.59,
    "silica": 1.45,
    "low-index (n = 1.0)": 1.00,
    "gold": np.sqrt(-48.5 + 3.6j),   # eps of gold at 1064 nm (Johnson & Christy)
}
RADIUS_DIELECTRIC = 50e-9   # radius for polystyrene, silica and low-index
RADIUS_GOLD = 20e-9         # gold is smaller so the dipole approx still works

# ---- stage 1 (beams) ----
S1_WAIST = 2e-6
S1_GRID_POINTS = 512
S1_GRID_HALF_WIDTH = 40e-6
S1_P_VALUES = [0, 1, 2]
S1_L_VALUES = [0, 1, 2, 3]
S1_Z_RANGE = 3.0          # propagate from -3 zR to 3 zR
S1_Z_PLANES = 61
S1_PARAXIAL_TEST_WAISTS = [2e-6, 1e-6, 0.6e-6]

# ---- stage 2 (forces) ----
S2_WAIST = 1e-6
S2_POWER = 0.1
S2_MODES = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]   # (p, l)
S2_R_MAX = 3e-6

# ---- stages 3, 4, 5 (polystyrene particle) ----
DYN_WAIST = 1e-6
ESCAPE_FRACTION = 0.02    # particle escaped when U is back to 2% of its minimum

# stage 3
S3_SEED = 1
S3_GAUSS_POWER = 1.0
S3_GAUSS_DT = 1e-5
S3_GAUSS_STEPS = 300000
S3_GAUSS_PARTICLES = 16
S3_RING_POWER = 1.0
S3_RING_MODES = [(0, 1), (0, 3), (1, 1)]
S3_STABILITY_MODES = [(0, 0), (0, 1), (0, 3)]
S3_STABILITY_DEPTHS = [1.5, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0]   # in units of kT
S3_STABILITY_PARTICLES = 200
S3_STABILITY_TIME = 4.0
S3_DT = 2e-5

# stage 4
S4_SEED = 7
S4_POWER = 1.0
S4_L_VALUES = [-2, -1, 0, 1, 2, 3, 4, 5]
S4_FIXED_RING_L_VALUES = [1, 2, 3, 4]
S4_FIXED_RING_FROM_L = 3      # ring radius of LG_0^3 is kept fixed
S4_PARTICLES = 100
S4_TIME = 20.0
S4_DT = 5e-5
S4_PECLET_POWERS = [1.0, 5.0, 20.0]

# stage 5
S5_RADII = np.geomspace(10e-9, 150e-9, 60)
S5_POWERS = np.geomspace(0.01, 10.0, 60)
S5_TRAP_THRESHOLD = 10.0      # trapped if U0 > 10 kT
