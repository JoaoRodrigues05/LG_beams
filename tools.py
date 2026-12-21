# tools.py
# helper functions for saving figures and results

import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config

um = 1e-6
nm = 1e-9
fN = 1e-15


def make_folder(stage):
    folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), config.RESULTS_FOLDER, "stage" + str(stage))
    os.makedirs(folder, exist_ok=True)
    return folder


def save_fig(fig, folder, name):
    fig.savefig(os.path.join(folder, name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_results(lines, folder, stage):
    f = open(os.path.join(folder, "stage" + str(stage) + "_results.txt"), "w")
    for line in lines:
        f.write(line + "\n")
    f.close()
    print("results saved in", folder)
