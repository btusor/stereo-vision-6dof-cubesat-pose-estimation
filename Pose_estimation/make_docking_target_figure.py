"""Report figure: docking interface (pocket outline, docking point, normal) on an IR image, drawn by
projecting the CAD pocket with the estimated pose of the pair. Run with no arguments."""
import json
import os

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon

import cubesat_model as cm
import cubesat_pose_lib as pl

HERE = os.path.dirname(os.path.abspath(__file__))
PAIR, CAMERA = "068", "right"            # SWITCH HERE: pair and camera of the image
CROP = (174, 214, 879, 586)              # x0, y0, width, height of the shown part
FS = 15                                  # label font size
USETEX = False                           # SWITCH HERE: True = real LaTeX (needs MiKTeX/TeX Live + cm-super); False = matplotlib's Computer Modern (same look)


def main():
    full = cv2.imread(os.path.join(HERE, "captures", f"{CAMERA}_{PAIR}.png"), cv2.IMREAD_GRAYSCALE)
    x0, y0, w, h = CROP
    img = full[y0:y0 + h, x0:x0 + w]
    off = np.array([x0, y0])
    d = json.load(open(os.path.join(HERE, "captures", f"left_{PAIR}_pose.json")))
    R, t = np.array(d["R_model_to_cam"]), np.array(d["t_mm"])
    cam = pl.load_camera(None, os.path.join(HERE, "camera_800.json"))
    m = cm.build_model()
    s = np.array([cam["baseline"] if CAMERA == "right" else 0.0, 0, 0])
    hy, hz = m["dock_size"][0] / 2, m["dock_size"][1] / 2
    dp = m["dock_point"]
    rect = np.array([dp + [0, a * hy, b * hz] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pr = pl.project(rect @ R.T + t - s, cam) - off
    pc, n = R @ dp + t - s, R @ m["dock_normal"]
    c, tip = pl.project(np.array([pc, pc + 60 * n]), cam) - off
    # LaTeX font (Computer Modern), like the report text; USETEX = False falls back to matplotlib's own cm font
    if USETEX:
        plt.rcParams.update({"text.usetex": True, "font.family": "serif", "font.serif": ["Computer Modern Roman"],
                             "text.latex.preamble": r"\usepackage{amsmath}"})
    else:
        plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                             "axes.formatter.use_mathtext": True})
    fig, ax = plt.subplots(figsize=(6.6, 6.6 * h / w))
    ax.imshow(img, cmap="gray", vmin=0, vmax=255)
    ax.axis("off")
    ax.add_patch(Polygon(pr, closed=True, fill=False, ec="black", lw=4.2, joinstyle="round"))
    ax.add_patch(Polygon(pr, closed=True, fill=False, ec="#ff9f1c", lw=2.2, joinstyle="round"))
    for col, lw in (("black", 4.0), ("#e63946", 2.2)):
        ax.annotate("", xy=tip, xytext=c, arrowprops=dict(arrowstyle="-|>,head_length=0.8,head_width=0.4", color=col, lw=lw, shrinkA=0, shrinkB=0))
    ax.plot(*c, "o", ms=7, mfc="#e63946", mec="white", mew=1.2)
    bb = dict(fc="white", ec="none", alpha=0.85, pad=2)
    ax.text(tip[0] - 10, tip[1] + 18, r"docking normal $\mathbf{n}$", color="#c1121f", fontsize=FS, ha="center", va="top", bbox=bb)
    ax.annotate("docking interface\n(pocket $62.1\\times21.4$~mm)" if USETEX else "docking interface\n(pocket $62.1\\times21.4$ mm)", xy=pr[1] + (pr[2] - pr[1]) * 0.5,
                xytext=(pr[2][0] + 70, pr[2][1] - 140), fontsize=FS, color="#b35c00", ha="left", va="center", bbox=bb,
                arrowprops=dict(arrowstyle="-", color="#b35c00", lw=1.2, shrinkA=2, shrinkB=3))
    ax.annotate("docking point", xy=c, xytext=(c[0] - 190, c[1] - 120), fontsize=FS, color="#c1121f", ha="center", va="center", bbox=bb,
                arrowprops=dict(arrowstyle="-", color="#c1121f", lw=1.2, shrinkA=2, shrinkB=5))
    fig.subplots_adjust(0, 0, 1, 1)
    out = os.path.join(HERE, "figures", "cubesat_docking_target")
    fig.savefig(out + ".png", dpi=250)
    fig.savefig(out + ".pdf")
    print("saved figures/cubesat_docking_target.pdf/.png")


if __name__ == "__main__":
    main()
