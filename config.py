# All the inputs of the project (SI units)

# light and water
WAVELENGTH = 1064e-9
N_WATER = 1.33
TEMPERATURE = 295.0
VISCOSITY = 0.95e-3

# beam
WAIST = 1e-6
POWER = 2.0

# particles: name and refractive index (must be larger than N_WATER)
MATERIALS = {"glass": 1.45, "sapphire": 1.75}
RADIUS = 50e-9

# simulations
DT = 2e-5
SEED = 1

# stage 1: beams
GRID_POINTS = 512
GRID_HALF_WIDTH = 15e-6
Z_PLANES = 31

# stage 2: forces
MODES = [(0, 0), (0, 1), (0, 2), (0, 3), (1, 0), (1, 1)]    # (p, l)

# stage 3: trapping
TRAP_L = [0, 1, 3]
TRAP_POWERS = [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]
TRAP_PARTICLES = 200
PATH_POWER = 0.25

# stage 4: orbits
ORBIT_L = [-1, 1, 2, 3, 4]
ORBIT_PARTICLES = 500
ORBIT_TIME = 5.0

# stage 5: radius and power map
MAP_RADII = [10e-9, 100e-9]
MAP_POWERS = [0.01, 10.0]
TRAP_DEPTH = 10.0    # minimum depth for a stable trap, in kT
