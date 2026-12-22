# python main.py      -> all the stages
# python main.py 3    -> only stage 3

import sys
from stages import stage1_beams, stage2_forces, stage3_trapping, stage4_orbits, stage5_map

stages = {1: stage1_beams, 2: stage2_forces, 3: stage3_trapping, 4: stage4_orbits, 5: stage5_map}

to_run = [int(arg) for arg in sys.argv[1:]] or [1, 2, 3, 4, 5]
for n in to_run:
    print("---------- Stage", n, "----------")
    stages[n].run()
