import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

um = 1e-6
nm = 1e-9
lines = []


def say(text=""):
    print(text)
    lines.append(text)


def folder(stage):
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", f"stage{stage}")
    os.makedirs(path, exist_ok=True)
    return path


def save_fig(fig, stage, name):
    fig.savefig(os.path.join(folder(stage), name), dpi=150, bbox_inches="tight")
    plt.close(fig)


def save_results(stage):
    with open(os.path.join(folder(stage), f"stage{stage}_results.txt"), "w") as f:
        f.write("\n".join(lines) + "\n")
    lines.clear()
