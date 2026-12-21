# main.py
# Run this file to run the project.
#   python main.py       -> runs the stages in config.STAGES_TO_RUN
#   python main.py 3     -> runs only stage 3
#   python main.py 1 2   -> runs stages 1 and 2

import sys
import time

import config
from stages import stage1_beams, stage2_forces, stage3_trapping, stage4_orbits, stage5_parameters

stages = {1: stage1_beams, 2: stage2_forces, 3: stage3_trapping, 4: stage4_orbits, 5: stage5_parameters}

if len(sys.argv) > 1:
    to_run = []
    for arg in sys.argv[1:]:
        to_run.append(int(arg))
else:
    to_run = config.STAGES_TO_RUN

for n in to_run:
    print("---------- Stage", n, "----------")
    t0 = time.time()
    stages[n].run()
    print("stage", n, "took", round(time.time() - t0), "s")
    print()
