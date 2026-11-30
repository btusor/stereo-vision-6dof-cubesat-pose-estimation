"""
Report figures of the SIMPLE CubeSat method (cubesat_simple.py), one panel per file (PNG + PDF), no
titles: the (a)/(b) labels and captions are LaTeX subfigures.

Run with no arguments (VS Code play button). It runs cubesat_simple.py on REPORT_PAIR and, if
results_simple/summary.csv exists (run cubesat_simple.py first), also makes the summary figure.
Output: figures/simple_<pair>/
  cubesat_e1a_gradient       gradient magnitude |g| of the left image (crop)
  cubesat_e1b_edges          thin edges after non-maximum suppression + threshold
  cubesat_e2a_mesh           all triangle edges of the STL mesh
  cubesat_e2b_cad_edges      the CAD edges kept (dihedral angle > 35 deg)
  cubesat_e2c_dihedral       histogram of the dihedral angles of the mesh edges
  cubesat_e3_hypotheses      the 24 hypotheses after the short alignment, sorted by score
  cubesat_e4a/b_precision    CAD edge samples coloured by their match value, best / second best
  cubesat_e4c/d_recall       image edges explained (green) or not (red), best / second best
  cubesat_e5_scores          bar chart of the 24 scores with precision and recall
  cubesat_e6a/b_alignment    final CAD edges | zoom: plate pose (orange) vs aligned (green)
  cubesat_e7_summary         correct vs best wrong score for every pair (from summary.csv)
  cubesat_s5a/s5b            docking figures (same as make_report_figures.py)
"""
import csv
import os
import shutil

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection

import cubesat_model as cm
import cubesat_pose_lib as pl
import cubesat_simple as cs
import cubesat_simple_lib as sl
import make_report_figures as mrf

HERE = os.path.dirname(os.path.abspath(__file__))
# SWITCH HERE: the pair shown in the report
REPORT_PAIR = "066"
BLUE, ORANGE, GREEN, RED, GREY = mrf.BLUE, mrf.ORANGE, mrf.GREEN, mrf.RED, mrf.GREY


def sat_box(D, model, pad=25):
    sil = pl.silhouette(D["R"], D["t"], model, D["cam"], D["L"].shape, 0.0)
    vv, uu = np.nonzero(sil)
    H, W = D["L"].shape
    return (int(max(uu.min() - pad, 0)), int(max(vv.min() - pad, 0)), int(min(uu.max() + pad, W)), int(min(vv.max() + pad, H)))


def cad_points(ax, R, t, model, cam, shape, col, s=1.2):
    vis, p, _ = sl.visible_cad(R, t, model, cam, shape, 0)
    ax.scatter(p[:, 0], p[:, 1], s=s, c=col, linewidths=0)


def fig_image_edges(D, box, out):
    im = D["ims"][0]
    u0, v0, u1, v1 = box
    fig, ax = mrf.img_fig(box)
    g = np.minimum(im["mag"] / im["g99"], 1.0)
    ax.imshow(g[v0:v1, u0:u1], cmap="magma", vmin=0, vmax=1, extent=(u0, u1, v1, v0))
    ax.axis("off")
    mrf.save(fig, out, "cubesat_e1a_gradient")
    fig, ax = mrf.img_fig(box)
    e = im["edges"][v0:v1, u0:u1]
    ax.imshow(np.where(e, 0, 255), cmap="gray", vmin=0, vmax=255, extent=(u0, u1, v1, v0), interpolation="nearest")
    ax.axis("off")
    mrf.save(fig, out, "cubesat_e1b_edges")
    return int(im["edges"].sum()), float(im["g99"])


def mesh_edges(model):
    """All edges of the triangle mesh with their dihedral angle (deg)."""
    T, N = model["tri"], model["tri_nrm"]
    V = np.round(T.reshape(-1, 3), 3)
    uniq, inv = np.unique(V, axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    E = np.sort(np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]]), axis=1)
    tri = np.tile(np.arange(len(F)), 3)
    o = np.lexsort((E[:, 1], E[:, 0]))
    E, tri = E[o], tri[o]
    i = np.nonzero(np.all(E[1:] == E[:-1], axis=1))[0]
    cosang = np.clip(np.einsum("ij,ij->i", N[tri[i]], N[tri[i + 1]]), -1, 1)
    return uniq[E[i]], np.degrees(np.arccos(cosang))


def fig_cad_edges(D, model, out):
    """Mesh edges vs CAD edges, drawn with the rotation of the test pair (orthographic view)."""
    seg, ang = mesh_edges(model)
    R = D["R"]

    def draw(segs, name, lw, col):
        P = segs @ R.T
        fig = plt.figure(figsize=(3.4, 3.4))
        ax = fig.add_axes([0, 0, 1, 1])
        ax.add_collection(LineCollection(P[:, :, :2], colors=col, linewidths=lw))
        ax.set_xlim(P[:, :, 0].min() - 3, P[:, :, 0].max() + 3)
        ax.set_ylim(P[:, :, 1].max() + 3, P[:, :, 1].min() - 3)
        ax.set_aspect("equal")
        ax.axis("off")
        mrf.save(fig, out, name)

    # hidden lines are not removed here: the figure shows what the STL contains
    draw(seg, "cubesat_e2a_mesh", 0.15, "#555555")
    draw(model["edge_seg"], "cubesat_e2b_cad_edges", 0.5, "#1a1a1a")
    fig, ax = mrf.plot_fig(h=2.4, w=3.6)
    ax.hist(ang[ang > 0.5], bins=np.arange(0, 181, 5), color=GREY)
    ax.axvline(cm.EDGE_ANGLE_DEG, color=RED, lw=1.5)
    ax.text(cm.EDGE_ANGLE_DEG + 3, ax.get_ylim()[1] * 0.9, f"{cm.EDGE_ANGLE_DEG:.0f}$^\\circ$", color=RED, va="top")
    ax.set_yscale("log")
    ax.set_xlabel("dihedral angle [deg]")
    ax.set_ylabel("mesh edges")
    mrf.save(fig, out, "cubesat_e2c_dihedral")
    return len(seg), int((ang > cm.EDGE_ANGLE_DEG).sum()), int((ang <= 0.5).sum())


def fig_hypotheses(D, model, box, out):
    hyps, k = D["hyps"], D["k_true"]
    u0, v0, u1, v1 = box
    w = 7.0
    h = w / 6 * (v1 - v0) / (u1 - u0) * 4 + 0.6
    fig, axes = plt.subplots(4, 6, figsize=(w, h))
    for i, (ax, hy) in enumerate(zip(axes.ravel(), hyps)):
        mrf.show(ax, D["L"], box)
        ok = (i == k) if k is not None else (i == 0)
        cad_points(ax, hy["R"], hy["t"], model, D["cam"], D["L"].shape, GREEN if ok else RED, s=0.15)
        ax.set_title(f"{i + 1}: {cs.short(hy['faces'])}\n{hy['score']:.3f}", fontsize=6.5, pad=1.5)
    fig.subplots_adjust(wspace=0.04, hspace=0.32, left=0.0, right=1.0, top=0.95, bottom=0.0)
    mrf.save(fig, out, "cubesat_e4_hypotheses")


def fig_precision_recall(D, model, out):
    hyps, cam, L = D["hyps"], D["cam"], D["L"]
    best, other = hyps[0], hyps[1]
    box = sat_box(D, model, 10)
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("pr", [RED, "#ffd23f", GREEN])
    for h, tag in ((best, "a"), (other, "b")):
        dbg = []
        sl.edge_fit(h["R"], h["t"], model, cam, D["ims"], debug=dbg)
        d0 = dbg[0]
        fig, ax = mrf.img_fig(box)
        mrf.show(ax, L, box)
        val = np.exp(-d0["d"] ** 2 / (2 * sl.SIGMA_PX ** 2))
        ax.scatter(d0["p"][:, 0], d0["p"][:, 1], s=1.0, c=val, cmap=cmap, vmin=0, vmax=1, linewidths=0)
        mrf.save(fig, out, f"cubesat_e5{tag}_precision")
        u0, v0, u1, v1 = d0["box"]
        e, dc = d0["edges"], d0["dcad"]
        ok = e & (np.exp(-dc ** 2 / (2 * sl.SIGMA_PX ** 2)) > 0.5)
        rgb = np.dstack([L[v0:v1, u0:u1]] * 3).astype(float) / 255 * 0.55
        rgb[e & ~ok] = matplotlib.colors.to_rgb(RED)
        rgb[ok] = matplotlib.colors.to_rgb(GREEN)
        fig, ax = mrf.img_fig(box)
        ax.imshow(rgb, extent=(u0, u1, v1, v0), interpolation="nearest")
        ax.set_xlim(box[0], box[2])
        ax.set_ylim(box[3], box[1])
        ax.axis("off")
        mrf.save(fig, out, f"cubesat_e5{chr(ord(tag) + 2)}_recall")
    fig = plt.figure(figsize=(3.6, 0.45))
    ax = fig.add_axes([0.05, 0.55, 0.9, 0.3])
    fig.colorbar(matplotlib.cm.ScalarMappable(cmap=cmap, norm=matplotlib.colors.Normalize(0, 1)), cax=ax, orientation="horizontal")
    ax.set_xlabel(r"match value $\exp(-d^2/2\sigma^2)$", fontsize=8)
    ax.tick_params(labelsize=7)
    mrf.save(fig, out, "cubesat_e5_colorbar")


def fig_scores(D, out):
    hyps, k = D["hyps"], D["k_true"]
    x = np.arange(1, 25)
    s = np.array([h["score"] for h in hyps])
    fig, ax = mrf.plot_fig(h=2.6, w=7.0)
    cols = [GREEN if (i == k if k is not None else i == 0) else GREY for i in range(24)]
    ax.bar(x, s, color=cols, width=0.7, label="score $p\\,r$")
    ax.plot(x, [h["precision"] for h in hyps], "o", ms=3.5, color=BLUE, label="precision $p$")
    ax.plot(x, [h["recall"] for h in hyps], "s", ms=3.5, color=ORANGE, label="recall $r$")
    ax.set_xticks(x)
    ax.set_xticklabels([cs.short(h["faces"]).replace(" ", "\n") for h in hyps], fontsize=5.5)
    ax.set_ylim(0, 1)
    ax.set_ylabel("value")
    ax.legend(loc="upper right", ncol=3)
    mrf.save(fig, out, "cubesat_e6_scores")


def fig_alignment(D, model, box, out):
    cam = D["cam"]
    dp = pl.project((D["R"] @ model["dock_point"] + D["t"])[None], cam)[0]
    z = 45
    zb = (int(dp[0] - z), int(dp[1] - z), int(dp[0] + z), int(dp[1] + z))
    fig, ax = mrf.img_fig(box)
    mrf.show(ax, D["L"], box)
    cad_points(ax, D["R"], D["t"], model, cam, D["L"].shape, GREEN, s=0.8)
    ax.add_patch(plt.Rectangle((zb[0], zb[1]), 2 * z, 2 * z, fill=False, ec="white", lw=1.2, ls="--"))
    mrf.save(fig, out, "cubesat_e7a_aligned")
    fig, ax = mrf.img_fig(zb)
    mrf.show(ax, D["L"], zb)
    cad_points(ax, D["R0"], D["t0"], model, cam, D["L"].shape, ORANGE, s=4)
    cad_points(ax, D["R"], D["t"], model, cam, D["L"].shape, GREEN, s=4)
    mrf.save(fig, out, "cubesat_e7b_zoom")


def fig_summary(out):
    f = os.path.join(cs.RESULTS, "summary.csv")
    if not os.path.isfile(f):
        print("no results_simple/summary.csv yet: run cubesat_simple.py first for the summary figure")
        return
    rows = [r for r in csv.DictReader(open(f)) if r["rank_of_correct"]]
    x = np.arange(len(rows))
    st = np.array([float(r["correct_score"]) for r in rows])
    sw = np.array([float(r["best_wrong_score"]) for r in rows])
    fig, ax = mrf.plot_fig(h=2.6, w=7.0)
    ax.vlines(x, sw, st, color=np.where(st > sw, GREEN, RED), lw=2)
    ax.plot(x, st, "o", color=GREEN, ms=5, label="correct orientation")
    ax.plot(x, sw, "x", color=RED, ms=5, label="best wrong orientation")
    ax.set_xticks(x)
    ax.set_xticklabels([r["pair"] for r in rows], rotation=90, fontsize=7)
    ax.set_ylim(0, max(st.max(), sw.max()) * 1.25)
    ax.set_ylabel("score $p\\,r$")
    ax.set_xlabel("test pair")
    ax.legend(loc="upper left", ncol=2)
    mrf.save(fig, out, "cubesat_e8_summary")


def main():
    model = cm.build_model()
    name = REPORT_PAIR
    lp = os.path.join(HERE, "captures", f"left_{name}.png")
    rp = os.path.join(HERE, "captures", f"right_{name}.png")
    res, D = cs.run(name, lp, rp, model, verbose=True)
    if res is None:
        raise SystemExit(f"{name}: no pose")
    out = os.path.join(HERE, "figures", f"simple_{name}")
    shutil.rmtree(out, ignore_errors=True)
    box = sat_box(D, model)
    n_edge, g99 = fig_image_edges(D, box, out)
    n_mesh, n_sharp, n_flat = fig_cad_edges(D, model, out)
    fig_hypotheses(D, model, box, out)
    fig_precision_recall(D, model, out)
    fig_scores(D, out)
    fig_alignment(D, model, box, out)
    mrf.fig_docking(D, model, box, out)
    fig_summary(out)
    print(f"figures in {os.path.relpath(out, HERE)}: {n_edge} edge pixels in the left image (g99 = {g99:.1f}); "
          f"mesh {n_mesh} edges, {n_flat} flat (0 deg), {n_sharp} sharp (> {cm.EDGE_ANGLE_DEG:.0f} deg)")


if __name__ == "__main__":
    main()
