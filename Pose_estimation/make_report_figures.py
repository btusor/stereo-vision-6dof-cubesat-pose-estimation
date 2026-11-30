"""
Simple report figures of one pair: one message per figure, few panels, no debug details.
(The detailed per-step debug figures stay in cubesat_plots.py / figures/<pair>/.)

Run with no arguments (VS Code play button): runs the pose pipeline on REPORT_PAIR and writes
figures/report_<pair>/cubesat_s1a..s5b.png/.pdf, one file per panel (no titles:
the (a)/(b) labels and captions are LaTeX subfigures). Optional: --pair 052.
  s1 features   corners found | stereo matches kept
  s2 plates     3D points on the image coloured by plate | top view of the 3D points
  s3 orientation  CAD edges of the chosen orientation | of the runner-up
  s4 refinement   final CAD edges | zoom: before vs after the edge refinement
  s5 docking    pocket + docking normal on the image | top view: cameras, satellite, normal
"""
import argparse
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Polygon

import cubesat_model as cm
import cubesat_plots as cplt
import cubesat_pose as cp
import cubesat_pose_lib as pl

HERE = os.path.dirname(os.path.abspath(__file__))
# SWITCH HERE: the pair shown in the report (066: docking face + 2 more plates visible, ~26 cm)
REPORT_PAIR = "066"

BLUE, ORANGE, GREEN, RED, YELLOW, GREY = "#2a78d6", "#eb6834", "#1baf7a", "#e34948", "#ff9f1c", "#9a9a9a"
PLATE = [BLUE, ORANGE, GREEN]
W = 7.0
plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.serif": ["DejaVu Serif"],
                     "font.size": 10, "axes.titlesize": 11, "legend.fontsize": 9, "legend.frameon": False,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.04, "pdf.fonttype": 42})


def show(ax, img, box):
    u0, v0, u1, v1 = box
    ax.imshow(img[v0:v1, u0:u1], cmap="gray", vmin=0, vmax=255, extent=(u0, u1, v1, v0))
    ax.set_xlim(u0, u1)
    ax.set_ylim(v1, v0)
    ax.axis("off")


def img_fig(box, h=3.2):
    """Figure with one image axis filling it, aspect of the crop box."""
    u0, v0, u1, v1 = box
    fig = plt.figure(figsize=(h * (u1 - u0) / (v1 - v0), h))
    ax = fig.add_axes([0, 0, 1, 1])
    return fig, ax


def plot_fig(h=3.2, w=3.4):
    fig, ax = plt.subplots(figsize=(w, h))
    ax.spines[["top", "right"]].set_visible(False)
    return fig, ax


def edges(ax, D, model, R, t, col, lw=0.8):
    segs, _ = cplt._segments(R, t, model, D["cam"], D["L"].shape, 0.0)
    ax.add_collection(LineCollection(segs, colors=col, linewidths=lw))


def save(fig, out, name):
    """One panel = one PNG (+ PDF); the (a)/(b) labels and captions come from LaTeX subfigures."""
    os.makedirs(out, exist_ok=True)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=250)
    plt.close(fig)


def fig_features(D, box, out):
    u0, v0, u1, v1 = box
    p = D["pts"]
    s = (p[:, 0] >= u0) & (p[:, 0] < u1) & (p[:, 1] >= v0) & (p[:, 1] < v1)
    fig, ax = img_fig(box)
    show(ax, D["L"], box)
    ax.plot(p[s, 0], p[s, 1], "o", ms=2.6, color=ORANGE, mec="none")
    save(fig, out, "cubesat_s1a_corners")
    m = D["m"]
    fig, ax = img_fig(box)
    show(ax, D["L"], box)
    ax.plot(m[:, 0], m[:, 1], "o", ms=4, color=BLUE, mec="white", mew=0.5)
    save(fig, out, "cubesat_s1b_matches")
    return int(s.sum()), len(m)


def fig_plates(D, box, out):
    m, lab, P = D["m"], D["label"], D["P"]
    fig, ax = img_fig(box)
    show(ax, D["L"], box)
    for k in range(len(D["normals"])):
        ax.plot(m[lab == k, 0], m[lab == k, 1], "o", ms=4.5, color=PLATE[k], mec="white", mew=0.5)
    save(fig, out, "cubesat_s2a_plate_points")
    fig, ax = plot_fig()
    for k in range(len(D["normals"])):
        Q = P[lab == k]
        ax.plot(Q[:, 0], Q[:, 2], "o", ms=4, color=PLATE[k], mec="white", mew=0.4, label=f"plate {k + 1}")
    zc = P[D["cand"]]
    ax.set_xlim(zc[:, 0].min() - 45, zc[:, 0].max() + 45)
    ax.set_ylim(zc[:, 2].min() - 45, zc[:, 2].max() + 30)
    ax.set_aspect("equal")
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Z [mm] (depth)")
    ax.legend(loc="upper left", ncol=3, handletextpad=0.1, columnspacing=0.8, bbox_to_anchor=(0, 1.04))
    save(fig, out, "cubesat_s2b_top_view")


def fig_orientation(D, model, box, out):
    for c, col, name in ((D["cands"][0], GREEN, "cubesat_s3a_chosen"), (D["cands"][1], RED, "cubesat_s3b_second")):
        fig, ax = img_fig(box)
        show(ax, D["L"], box)
        edges(ax, D, model, c["R"], c["t"], col)
        save(fig, out, name)
    return D["cands"][0]["score"], D["cands"][1]["score"]


def fig_refinement(D, model, box, out):
    cam = D["cam"]
    dp = pl.project((D["R"] @ model["dock_point"] + D["t"])[None], cam)[0]
    z = 75
    zb = (int(dp[0] - z), int(dp[1] - z), int(dp[0] + z), int(dp[1] + z))
    fig, ax = img_fig(box)
    show(ax, D["L"], box)
    edges(ax, D, model, D["R"], D["t"], GREEN, 0.7)
    ax.add_patch(plt.Rectangle((zb[0], zb[1]), 2 * z, 2 * z, fill=False, ec="white", lw=1.2, ls="--"))
    save(fig, out, "cubesat_s4a_final")
    fig, ax = img_fig(zb)
    show(ax, D["L"], zb)
    edges(ax, D, model, D["R0"], D["t0"], ORANGE, 1.6)
    edges(ax, D, model, D["R"], D["t"], GREEN, 1.6)
    save(fig, out, "cubesat_s4b_zoom")


def fig_docking(D, model, box, out):
    cam, R, t = D["cam"], D["R"], D["t"]
    Td, dock = D["T_dock"], D["dock"]
    dp3, dn = Td[:3, 3], Td[:3, 2]
    c, tip = pl.project(np.array([dp3, dp3 + 60 * dn]), cam)
    u0, v0, u1, v1 = box                                   # widen the crop so the arrow tip fits
    box = (int(max(min(u0, tip[0] - 40), 0)), int(max(min(v0, tip[1] - 40), 0)),
           int(min(max(u1, tip[0] + 40), D["L"].shape[1])), int(min(max(v1, tip[1] + 50), D["L"].shape[0])))
    fig, ax = img_fig(box)
    show(ax, D["L"], box)
    hy, hz = model["dock_size"][0] / 2, model["dock_size"][1] / 2
    rect = np.array([model["dock_point"] + [0, a * hy, b * hz] for a, b in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pr = pl.project(rect @ R.T + t, cam)
    ax.add_patch(Polygon(pr, closed=True, fill=False, ec="black", lw=3.6))
    ax.add_patch(Polygon(pr, closed=True, fill=False, ec=YELLOW, lw=1.8))
    for col, lw in (("black", 3.4), (RED, 1.8)):
        ax.annotate("", xy=tip, xytext=c, arrowprops=dict(arrowstyle="-|>,head_length=0.7,head_width=0.35", color=col, lw=lw, shrinkA=0, shrinkB=0))
    ax.plot(*c, "o", ms=6, mfc=RED, mec="white", mew=1)
    ax.text(tip[0], tip[1] + 12, r"$\mathbf{n}$", color=RED, fontsize=14, ha="center", va="top",
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1.5))
    save(fig, out, "cubesat_s5a_docking_image")
    fig, ax = plot_fig()
    C, E = pl.box_corners(model)
    Xc = C @ R.T + t
    for a, b in E:
        ax.plot([Xc[a, 0], Xc[b, 0]], [Xc[a, 2], Xc[b, 2]], color=GREY, lw=0.9)
    ax.plot([0, cam["baseline"]], [0, 0], "^", color="black", ms=8)
    ax.text(cam["baseline"] / 2, -18, "camera", ha="center", va="top")
    ax.plot([0, dp3[0]], [0, dp3[2]], color=BLUE, lw=1)
    ax.text(dp3[0] / 2 + 8, dp3[2] / 2, f"{dock['range_mm']:.0f} mm", color=BLUE, ha="left", va="center")
    ax.annotate("", xy=(dp3[0] + 60 * dn[0], dp3[2] + 60 * dn[2]), xytext=(dp3[0], dp3[2]),
                arrowprops=dict(arrowstyle="-|>", color=RED, lw=2))
    ax.plot(dp3[0], dp3[2], "o", color=RED, ms=5)
    ax.text(dp3[0] + 70 * dn[0], dp3[2] + 70 * dn[2], r"$\mathbf{n}$", color=RED, fontsize=14, ha="center", va="center")
    ax.set_aspect("equal")
    xs = np.r_[Xc[:, 0], 0, cam["baseline"], dp3[0] + 70 * dn[0]]
    ax.set_xlim(xs.min() - 30, xs.max() + 30)
    ax.set_ylim(-50, Xc[:, 2].max() + 20)
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Z [mm] (depth)")
    save(fig, out, "cubesat_s5b_top_view")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", default=REPORT_PAIR)
    a = ap.parse_args()
    lp = os.path.join(HERE, "captures", f"left_{a.pair}.png")
    rp = os.path.join(HERE, "captures", f"right_{a.pair}.png")
    model = cm.build_model()
    _, D = cp.run(lp, rp, model, plots=False, verbose=False)
    if D is None:
        raise SystemExit(f"{a.pair}: no pose")
    box = cplt._sat_box(D, model, pad=25)
    out = os.path.join(HERE, "figures", f"report_{a.pair}")
    import shutil
    shutil.rmtree(out, ignore_errors=True)
    nc, nm = fig_features(D, box, out)
    fig_plates(D, box, out)
    s0, s1 = fig_orientation(D, model, box, out)
    fig_refinement(D, model, box, out)
    fig_docking(D, model, box, out)
    print(f"10 panels (PNG + PDF) in {os.path.relpath(out, HERE)}; corners {nc}, matches {nm}, scores {s0:.2f} / {s1:.2f}")


if __name__ == "__main__":
    main()
