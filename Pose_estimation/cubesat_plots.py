"""
Debug / analysis figures of the CubeSat pose pipeline, one figure per step, made for the LaTeX report.
Called from cubesat_pose.py (all_figures); can also be imported from your own scripts.

Every figure is saved twice: figures/<pair>/NN_name.png (200 dpi) and .pdf (vector, for LaTeX
\\includegraphics). White background, 7.2 in wide (full text width), 8 pt text, colours from one
colour-blind-checked palette (blue, orange, aqua, magenta; grey = "nothing / rejected").

  01_input         raw pair, rectification (epipolar rows), one correspondence with its disparity
  02_corners       Shi-Tomasi response, picked corners, score histogram
  03_matching      what happened to every corner (ZNCC + left/right check), ZNCC curves, statistics
  04_points_3d     triangulated points: disparity, top view with the satellite cluster, depth error
  05_plates        RANSAC plates: points per plate, 3D view, point-to-plane residuals
  06_hypotheses    24 first scores, precision-recall of the refined candidates, final ranking
  07_recall        why the wrong orientations lose: image edges explained / unexplained by the CAD
  08_convergence   the LM iterations: residuals, step sizes, distance of the docking vector to the end
  09_residuals     edge residuals (left/right), stereo point residuals, where they are on the image
  10_before_after  plate-only pose vs final pose on the image, zoom at the docking pocket
  11_uncertainty   formal 1-sigma (sandwich covariance) vs left-only / right-only fit, block size
  12_docking       docking frame: pocket on the image, top view, CAD view, all numbers
"""
import os

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
from matplotlib.patches import Ellipse, Polygon

import cubesat_pose_lib as pl

# ---------------------------------------------------------------------------------------------
# style
# ---------------------------------------------------------------------------------------------
BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948")
INK, INK2, MUTED, GRID, AXIS = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
FACE_RGB = [BLUE, ORANGE, AQUA]
STATUS_COL = [BLUE, MUTED, ORANGE, AQUA, MAGENTA]     # matched, no peak, low ZNCC, ambiguous, failed L/R
STATUS_TXT = ["matched", "no peak / border", "ZNCC below threshold", "ambiguous (2nd peak)", "failed left/right check"]
W = 7.2


def _style():
    plt.rcParams.update({
        "font.family": "sans-serif", "font.size": 8, "text.color": INK, "axes.labelcolor": INK2,
        "xtick.color": INK2, "ytick.color": INK2, "axes.edgecolor": AXIS, "axes.linewidth": 0.6,
        "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True, "grid.color": GRID,
        "grid.linewidth": 0.5, "axes.axisbelow": True, "axes.titlesize": 8, "axes.labelsize": 8,
        "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 7, "legend.frameon": False,
        "figure.facecolor": "white", "axes.facecolor": "white", "savefig.facecolor": "white",
        "savefig.bbox": "tight", "savefig.pad_inches": 0.05, "pdf.fonttype": 42, "lines.linewidth": 1.2,
    })


_style()


def _save(fig, folder, name):
    os.makedirs(folder, exist_ok=True)
    p = os.path.join(folder, name)
    fig.savefig(p + ".png", dpi=200)
    fig.savefig(p + ".pdf")
    plt.close(fig)
    return [p + ".png", p + ".pdf"]


def _title(ax, s):
    ax.set_title(s, loc="left", fontsize=8, color=INK, pad=4)


def _sat_box(D, model, pad=35):
    """Pixel box around the satellite (from the final pose), for the zoomed image panels."""
    cam, (H, Wd) = D["cam"], D["L"].shape
    uv = pl.project(model["surface"][::25] @ D["R"].T + D["t"], cam)
    u0, v0 = np.floor(uv.min(0) - pad).astype(int), None
    u0, v0 = np.floor(uv.min(0) - pad).astype(int)
    u1, v1 = np.ceil(uv.max(0) + pad).astype(int)
    return max(u0, 0), max(v0, 0), min(u1, Wd), min(v1, H)


def _img(ax, img, box, grid=False):
    u0, v0, u1, v1 = box
    ax.imshow(img[v0:v1, u0:u1], cmap="gray", vmin=0, vmax=255, extent=(u0 - .5, u1 - .5, v1 - .5, v0 - .5),
              interpolation="bilinear")
    ax.set_xlim(u0 - .5, u1 - .5)
    ax.set_ylim(v1 - .5, v0 - .5)
    ax.set_xlabel("u [px]")
    ax.set_ylabel("v [px]")
    ax.grid(grid)


def _segments(R, t, model, cam, shape, shift, vis=None):
    """CAD edge samples (visible in this camera) as 2D line segments in pixels."""
    if vis is None:
        vis = pl.visible_edges_cam(R, t, model, cam, shape, shift)
    X, Dd, hl = model["edge_pts"][vis], model["edge_dir"][vis], model["edge_len"][vis] / 2
    sh = np.array([shift, 0.0, 0.0])
    a = pl.project((X - Dd * hl[:, None]) @ R.T + t - sh, cam)
    b = pl.project((X + Dd * hl[:, None]) @ R.T + t - sh, cam)
    return np.stack([a, b], 1), vis


def _dil(m):
    o = m.copy()
    o[1:] |= m[:-1]
    o[:-1] |= m[1:]
    o[:, 1:] |= m[:, :-1]
    o[:, :-1] |= m[:, 1:]
    return o


def _short(names):
    return " ".join(n.split()[0] for n in names)


def _legend_dots(ax, items, loc="upper right", **kw):
    h = [plt.Line2D([], [], marker="o", ls="", color=c, markersize=4, label=l) for c, l in items]
    return ax.legend(handles=h, loc=loc, **kw)


# ---------------------------------------------------------------------------------------------
# 01 input
# ---------------------------------------------------------------------------------------------
def fig_input(D, model):
    L, R = D["L"], D["R_img"]
    m, cand = D["m"], D["cand"]
    fig, axs = plt.subplots(1, 2, figsize=(W, 2.9))
    for ax, im, t in ((axs[0], L, "(a) left IR image (reference)"), (axs[1], R, "(b) right IR image")):
        ax.imshow(im, cmap="gray", vmin=0, vmax=255)
        for v in (150, 300, 450, 600):
            ax.axhline(v, color=ORANGE, lw=0.6, alpha=0.9)
        ax.set_xlabel("u [px]")
        ax.set_ylabel("v [px]")
        ax.grid(False)
        _title(ax, t)
    i = np.nonzero(cand)[0]
    j = i[np.argmax(m[i, 3])]
    u, v, d = m[j, 0], m[j, 1], m[j, 2]
    axs[0].plot(u, v, "o", mfc="none", mec=BLUE, ms=9, mew=1.5)
    axs[1].plot(u - d, v, "o", mfc="none", mec=BLUE, ms=9, mew=1.5)
    axs[1].annotate("", xy=(u - d, v - 40), xytext=(u, v - 40), arrowprops=dict(arrowstyle="<->", color=BLUE, lw=1))
    axs[1].text(u - d / 2, v - 55, f"disparity d = {d:.1f} px", color=BLUE, ha="center", fontsize=7,
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=1.5))
    axs[0].text(8, 40, f"{L.shape[1]}x{L.shape[0]}, rectified: a point keeps its row\n(orange rows) and only moves left by d",
                color="white", fontsize=7, va="top", bbox=dict(fc="black", ec="none", alpha=0.55, pad=2))
    fig.suptitle(f"Step 0, input: pair {D['name']}", x=0.01, ha="left", fontsize=9, y=0.97)
    return fig


# ---------------------------------------------------------------------------------------------
# 02 corners
# ---------------------------------------------------------------------------------------------
def fig_corners(D, model, box):
    u0, v0, u1, v1 = box
    sc, pts = D["score"], D["pts"]
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.7), gridspec_kw=dict(width_ratios=[1, 1, 0.9]))
    _img(axs[0], D["L"], box)
    inb = (pts[:, 0] >= u0) & (pts[:, 0] < u1) & (pts[:, 1] >= v0) & (pts[:, 1] < v1)
    axs[0].plot(pts[inb, 0], pts[inb, 1], "o", ms=2.5, mfc="none", mec=ORANGE, mew=0.7)
    _title(axs[0], f"(a) {len(pts)} corners, {inb.sum()} in view")
    lg = np.log10(np.maximum(sc[v0:v1, u0:u1], 0) / sc.max() + 1e-5)
    axs[1].imshow(lg, cmap="Blues", extent=(u0 - .5, u1 - .5, v1 - .5, v0 - .5), vmin=-4, vmax=0)
    axs[1].set_xlabel("u [px]")
    axs[1].grid(False)
    axs[1].set_yticks([])
    _title(axs[1], "(b) response, log10 rel. to max")
    s = sc[np.round(pts[:, 1]).astype(int), np.round(pts[:, 0]).astype(int)]
    axs[2].hist(np.log10(s / sc.max()), bins=30, color=BLUE, edgecolor="white", lw=0.4)
    thr = D["cfg"]["corners"]["quality"] * np.percentile(sc, 99.5) / sc.max()
    axs[2].axvline(np.log10(thr), color=ORANGE, lw=1)
    axs[2].text(np.log10(thr) + 0.15, axs[2].get_ylim()[1] * 0.75, "quality threshold:\n0.01 x 99.5th percentile", color=INK2, fontsize=6.5, va="top")
    axs[2].set_xlabel("log10 (response / max)")
    axs[2].set_ylabel("corners")
    _title(axs[2], "(c) picked corners")
    fig.suptitle("Step 1, Shi-Tomasi corners (own implementation: 3x3 non-max. suppression, 6 px spacing, sub-pixel parabola)",
                 x=0.01, ha="left", fontsize=8.5, y=1.02)
    fig.subplots_adjust(wspace=0.32)
    return fig


# ---------------------------------------------------------------------------------------------
# 03 matching
# ---------------------------------------------------------------------------------------------
def fig_matching(D, model, box):
    u0, v0, u1, v1 = box
    pts, dbg, st = D["pts"], D["match_dbg"], D["match_stats"]
    cfg = D["cfg"]["stereo"]
    fig = plt.figure(figsize=(W, 5.6))
    gs = fig.add_gridspec(2, 2, hspace=0.62, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    _img(ax, D["L"], box)
    for k in (1, 2, 3, 4, 0):
        sel = (dbg["status"] == k) & (pts[:, 0] >= u0) & (pts[:, 0] < u1) & (pts[:, 1] >= v0) & (pts[:, 1] < v1)
        ax.plot(pts[sel, 0], pts[sel, 1], "o", ms=3.2 if k == 0 else 2.2, color=STATUS_COL[k], mec="white", mew=0.3 if k == 0 else 0)
    _title(ax, "(a) fate of every corner (colours as in d)")
    counts = [st["matched"], st["no_peak"], st["low_score"], st["ambiguous"], st["failed_lr"]]
    # (b) disparity of matches
    ax = fig.add_subplot(gs[0, 1])
    ok = dbg["status"] >= 2
    ax.scatter(dbg["disp"][ok], dbg["zncc"][ok], s=3, c=[STATUS_COL[k] for k in dbg["status"][ok]], lw=0)
    mm = dbg["status"] == 0
    ax.scatter(dbg["disp"][mm], dbg["zncc"][mm], s=6, color=BLUE, lw=0)
    ax.axhline(cfg["min_zncc"], color=INK2, lw=0.8)
    ax.text(470, cfg["min_zncc"] - 0.012, f"threshold {cfg['min_zncc']}", ha="right", va="top", fontsize=6.5, color=INK2,
            bbox=dict(fc="white", ec="none", alpha=0.85, pad=1))
    ax.set_xlabel("best-peak disparity [px]")
    ax.set_ylabel("best ZNCC")
    _title(ax, "(b) best ZNCC peak vs disparity")
    # (c) ZNCC curves
    L = D["L"].astype(float)
    R = D["R_img"].astype(float)
    inbox = (pts[:, 0] >= u0) & (pts[:, 0] < u1) & (pts[:, 1] >= v0) & (pts[:, 1] < v1)
    ex = []
    for k, col, lab in ((0, BLUE, "matched"), (3, AQUA, "ambiguous"), (2, ORANGE, "ZNCC too low")):
        c = np.nonzero((dbg["status"] == k) & inbox)[0]
        if len(c):
            c = c[np.argsort(-dbg["zncc"][c])[len(c) // 3]] if k == 0 else c[len(c) // 2]
            ex.append((c, col, lab))
    ax = fig.add_subplot(gs[1, 0])
    for c, col, lab in ex:
        r = pl.zncc_row(L, R, pts[c, 0], pts[c, 1], cfg["half"], cfg["dmin"], cfg["dmax"], +1)
        if r is None:
            continue
        ax.plot(r[0], r[1], color=col, lw=0.9, label=f"{lab}: corner ({pts[c, 0]:.0f}, {pts[c, 1]:.0f})")
    ax.axhline(cfg["min_zncc"], color=INK2, lw=0.8)
    ax.set_xlabel("disparity d [px]")
    ax.set_ylabel("ZNCC (15x15 patch)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.22), fontsize=6.5)
    _title(ax, "(c) ZNCC along the row of the right image")
    # (d) bars
    ax = fig.add_subplot(gs[1, 1])
    y = np.arange(5)[::-1]
    ax.barh(y, counts, color=STATUS_COL, height=0.55)
    for yy, c in zip(y, counts):
        ax.text(c + max(counts) * 0.01, yy, f"{c}", va="center", fontsize=7, color=INK2)
    ax.set_yticks(y)
    ax.set_yticklabels(["matched", "no peak", "low ZNCC", "ambiguous", "failed L/R"])
    ax.set_xlabel("corners")
    ax.grid(False)
    ax.grid(axis="x")
    _title(ax, f"(d) {st['matched']} of {st['corners']} corners survive")
    fig.suptitle(f"Step 2, stereo matching: 15x15 ZNCC along the row, d = {cfg['dmin']}..{cfg['dmax']} px, uniqueness >= {cfg['min_unique']}, "
                 f"left/right check \u00b1{cfg['lr_tol']} px", x=0.01, ha="left", fontsize=8.5, y=0.97)
    return fig


# ---------------------------------------------------------------------------------------------
# 04 3D points
# ---------------------------------------------------------------------------------------------
def _box_top_view(ax, R, t, model, color=MUTED, lw=0.8, dock_color=None):
    C, E = pl.box_corners(model)
    Xc = C @ R.T + t
    for a, b in E:
        ax.plot([Xc[a, 0], Xc[b, 0]], [Xc[a, 2], Xc[b, 2]], color=color, lw=lw)
    if dock_color:
        h = model["half"]
        Q = np.array([[-h[0], sy * h[1], sz * h[2]] for sy, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) @ R.T + t
        ax.add_patch(Polygon(Q[:, [0, 2]], closed=True, fc=dock_color, ec=dock_color, alpha=0.18, lw=0))


def fig_points_3d(D, model, box):
    m, P, cand, seed = D["m"], D["P"], D["cand"], D["seed"]
    cam = D["cam"]
    fig = plt.figure(figsize=(W, 3.3))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.15, 1, 0.95], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    _img(ax, D["L"], box)
    u0, v0, u1, v1 = box
    sel = (m[:, 0] >= u0) & (m[:, 0] < u1) & (m[:, 1] >= v0) & (m[:, 1] < v1)
    sc = ax.scatter(m[sel, 0], m[sel, 1], c=m[sel, 2], s=9, cmap="Blues", vmin=m[sel, 2].min() - 60, vmax=m[sel, 2].max(), edgecolor=INK2, linewidth=0.3)
    cb = fig.colorbar(sc, ax=ax, orientation="horizontal", fraction=0.05, pad=0.22)
    cb.set_label("disparity [px]", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    _title(ax, f"(a) {len(m)} matches, by disparity")
    ax = fig.add_subplot(gs[1])
    ax.plot(P[~cand, 0], P[~cand, 2], "o", ms=2.5, color=MUTED, lw=0, label=f"outside the satellite region ({(~cand).sum()})")
    ax.plot(P[cand, 0], P[cand, 2], "o", ms=3, color=BLUE, lw=0, label=f"satellite region ({cand.sum()})")
    ax.plot(P[seed, 0], P[seed, 2], "o", ms=5.5, mfc="none", mec=INK, mew=0.7, lw=0, label=f"DBSCAN seed cluster ({seed.sum()})")
    _box_top_view(ax, D["R"], D["t"], model, color=ORANGE, lw=0.7)
    ax.plot([0], [0], marker="^", color=INK, ms=6)
    ax.set_xlabel("X [mm] (right)")
    ax.set_ylabel("Z [mm] (forward)")
    ax.set_aspect("equal")
    zc = P[cand]
    ax.set_xlim(zc[:, 0].min() - 50, zc[:, 0].max() + 50)
    ax.set_ylim(zc[:, 2].min() - 50, zc[:, 2].max() + 50)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), fontsize=6, handletextpad=0.2)
    _title(ax, "(b) top view (orange: CAD box)")
    ax = fig.add_subplot(gs[2])
    Z = np.linspace(120, 450, 100)
    for sd, ls in ((0.25, "-"), (0.5, "--")):
        ax.plot(Z, pl.depth_sigma(Z, cam, sd), ls, color=BLUE if sd == 0.25 else ORANGE, label=rf"$\sigma_d$ = {sd} px")
    zs = P[cand, 2]
    ax.axvspan(zs.min(), zs.max(), color=BLUE, alpha=0.12, lw=0)
    ax.text(zs.mean(), ax.get_ylim()[1] * 0.95, "satellite", ha="center", fontsize=6.5, color=INK2)
    ax.set_xlabel("depth Z [mm]")
    ax.set_ylabel(r"$\sigma_Z = Z^2 \sigma_d / (f B)$ [mm]")
    ax.legend(loc="lower right", fontsize=6.5)
    _title(ax, "(c) depth error of stereo")
    fig.suptitle(f"Step 3, triangulation (Z = f B / d, f = {cam['fx']:.1f} px, B = {cam['baseline']:.1f} mm) and the satellite cluster",
                 x=0.01, ha="left", fontsize=8.5, y=1.02)
    return fig


# ---------------------------------------------------------------------------------------------
# 05 plates
# ---------------------------------------------------------------------------------------------
def fig_plates(D, model, box):
    P, label, normals = D["P"], D["label"], D["normals"]
    m = D["m"]
    u0, v0, u1, v1 = box
    fig = plt.figure(figsize=(W, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1, 1.1, 0.9], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    _img(ax, D["L"], box)
    other = (label < 0) & D["cand"]
    ax.plot(m[other, 0], m[other, 1], "o", ms=2.5, color=MUTED, lw=0)
    for k in range(len(normals)):
        s = label == k
        ax.plot(m[s, 0], m[s, 1], "o", ms=3.5, color=FACE_RGB[k], mec="white", mew=0.3, lw=0)
    _title(ax, "(a) points per plate")
    ax = fig.add_subplot(gs[1], projection="3d")
    cs = P[D["cand"]]
    ctr = cs.mean(0)
    for k in range(len(normals)):
        Q = P[label == k]
        ax.scatter(Q[:, 0], Q[:, 2], -Q[:, 1], s=6, color=FACE_RGB[k], depthshade=False, lw=0)
        c0 = Q.mean(0)
        n = normals[k]
        a = np.cross(n, [0, 1, 0])
        a = a / np.linalg.norm(a) if np.linalg.norm(a) > 1e-6 else np.cross(n, [1, 0, 0])
        b = np.cross(n, a)
        ext = 0.5 * np.linalg.norm(Q[:, None] - Q[None], axis=2).max() + 5
        corners = np.array([c0 + ext * (sa * a + sb * b) for sa, sb in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
        from mpl_toolkits.mplot3d.art3d import Poly3DCollection
        ax.add_collection3d(Poly3DCollection([corners[:, [0, 2, 1]] * [1, 1, -1]], facecolor=FACE_RGB[k], alpha=0.18, edgecolor=FACE_RGB[k], lw=0.5))
        ax.quiver(c0[0], c0[2], -c0[1], 40 * n[0], 40 * n[2], -40 * n[1], color=FACE_RGB[k], lw=1.2)
    r = 90
    ax.set_xlim(ctr[0] - r, ctr[0] + r)
    ax.set_ylim(ctr[2] - r, ctr[2] + r)
    ax.set_zlim(-ctr[1] - r, -ctr[1] + r)
    ax.set_box_aspect((1, 1, 1))
    ax.set_xlabel("X [mm]", fontsize=7, labelpad=-8)
    ax.set_ylabel("Z [mm]", fontsize=7, labelpad=-8)
    ax.set_zlabel("-Y [mm]", fontsize=7, labelpad=-10)
    ax.tick_params(labelsize=5.5, pad=-4)
    ax.view_init(elev=24, azim=-48)
    _title(ax, "(b) fitted plates (normals 40 mm)")
    ax = fig.add_subplot(gs[2])
    bins = np.linspace(-3, 3, 25)
    for k in range(len(normals)):
        Q = P[label == k]
        d = (Q - Q.mean(0)) @ normals[k]
        ax.hist(d, bins=bins, histtype="step", color=FACE_RGB[k], lw=1.3, label=f"plate {k + 1}: {len(Q)} pts, rms {D['plane_rms'][k]:.2f} mm")
    ax.set_xlabel("distance to the plane [mm]")
    ax.set_ylabel("points")
    ax.legend(loc="upper left", fontsize=6.3, bbox_to_anchor=(0.0, 1.0))
    ang = ", ".join(f"{a:.1f}" for a in D["plane_angles"])
    _title(ax, f"(c) flatness; angles {ang} deg")
    fig.suptitle("Step 4, sequential RANSAC plates (|d| < 2 mm, extent < 165 mm, mutually nearly perpendicular), normals towards the camera",
                 x=0.01, ha="left", fontsize=8.5, y=1.03)
    return fig


# ---------------------------------------------------------------------------------------------
# 06 hypotheses
# ---------------------------------------------------------------------------------------------
def fig_hypotheses(D, model):
    hyps, cands = D["hyps"], D["cands"]
    fig = plt.figure(figsize=(W, 3.0))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.1, 1.0, 0.9], wspace=0.5)
    ax = fig.add_subplot(gs[0])
    sc = np.array([h["total"] for h in hyps])
    k = len(cands)
    ax.bar(np.arange(len(sc)), sc, color=[BLUE] * k + [MUTED] * (len(sc) - k), width=0.7)
    ax.set_xlabel("hypothesis rank (first score)")
    ax.set_ylabel("edge score x in-box share")
    ax.set_xticks([0, 5, 10, 15, 20, 23])
    ax.set_xticklabels([1, 6, 11, 16, 21, 24])
    ax.text(k / 2 - 0.5, sc.max() * 1.04, f"top {k}: refined", ha="center", color=BLUE, fontsize=7)
    _title(ax, "(a) 24 axis permutations of the plates")
    ax = fig.add_subplot(gs[1])
    pp = np.linspace(0.2, 0.6, 50)
    best = cands[0]["score"]
    for lv in (0.1, 0.15, 0.2):
        ax.plot(pp, lv / pp, color=AXIS, lw=0.7, zorder=0)
        ax.text(0.615, lv / 0.615, f"p x r = {lv}", fontsize=5.8, color=MUTED, ha="right", va="bottom")
    for i, c in enumerate(cands):
        col = BLUE if i == 0 else (ORANGE if i == 1 else MUTED)
        ax.plot(c["precision"], c["recall"], "o", color=col, ms=6 if i == 0 else 4.5)
        ax.annotate(_short(c["names"]), (c["precision"], c["recall"]), xytext=(4, 3 if i else -9), textcoords="offset points", fontsize=6.3, color=INK2)
    ax.set_xlim(0.25, 0.62)
    ax.set_ylim(0.1, 0.78)
    ax.set_xlabel("precision (CAD edges found)")
    ax.set_ylabel("recall (image edges explained)")
    _title(ax, "(b) after refinement")
    ax = fig.add_subplot(gs[2])
    sc2 = [c["score"] for c in cands]
    y = np.arange(len(cands))[::-1]
    ax.barh(y, sc2, color=[BLUE] + [MUTED] * (len(cands) - 1), height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([_short(c["names"]) for c in cands], fontsize=6.3)
    for yy, s in zip(y, sc2):
        ax.text(s + 0.004, yy, f"{s:.3f}", va="center", fontsize=6.5, color=INK2)
    ax.set_xlabel("precision x recall")
    ax.grid(False)
    ax.grid(axis="x")
    _title(ax, f"(c) winner / runner-up = {D['margin']:.2f}")
    fig.suptitle("Steps 5-6, which of the 24 orientations is the real one? Refine the best candidates on the image edges, rank by precision x recall of the feature edges",
                 x=0.01, ha="left", fontsize=8.2, y=1.03)
    return fig


# ---------------------------------------------------------------------------------------------
# 07 recall maps
# ---------------------------------------------------------------------------------------------
def fig_recall(D, model, box):
    cam, grads, emaps = D["cam"], D["grads"], D["emaps"]
    cands = D["cands"][:2]
    fig, axs = plt.subplots(1, len(cands), figsize=(W, 3.3))
    axs = np.atleast_1d(axs)
    for ax, c, tag in zip(axs, cands, ("winner", "runner-up")):
        dbg = []
        prec, rec = pl.precision_recall(c["R"], c["t"], model, cam, grads, emaps, debug=dbg)
        d = dbg[0]
        u0, v0, u1, v1 = d["box"]
        g = D["L"][v0:v1, u0:u1].astype(float) / 255.0
        rgb = np.dstack([0.25 + 0.55 * g] * 3)
        for mask, col in ((_dil(d["edges"] & ~d["explained"]), ORANGE), (_dil(d["explained"]), AQUA)):
            rgb[mask] = matplotlib.colors.to_rgb(col)
        ax.imshow(rgb, extent=(u0 - .5, u1 - .5, v1 - .5, v0 - .5), interpolation="nearest")
        segs, vis = _segments(c["R"], c["t"], model, cam, D["L"].shape, 0.0)
        f = model["feature"][vis]
        ax.add_collection(LineCollection(segs[f], colors=BLUE, linewidths=0.5, alpha=0.9))
        ax.set_xlim(u0 - .5, u1 - .5)
        ax.set_ylim(v1 - .5, v0 - .5)
        ax.set_xlabel("u [px]")
        ax.set_ylabel("v [px]")
        ax.grid(False)
        _title(ax, f"({'a' if tag == 'winner' else 'b'}) {tag}: faces {_short(c['names'])}\nprecision {prec:.2f}, recall {rec:.2f}")
    h = [plt.Line2D([], [], color=AQUA, lw=3, label="image edge explained by a CAD feature edge (<= 2 px)"),
         plt.Line2D([], [], color=ORANGE, lw=3, label="image edge the CAD cannot explain"),
         plt.Line2D([], [], color=BLUE, lw=1, label="projected CAD feature edges")]
    fig.legend(handles=h, loc="lower center", ncol=3, fontsize=6.8, bbox_to_anchor=(0.5, -0.1))
    fig.suptitle("Step 6, recall: a wrong orientation leaves the real edges of the pocket, holes and chips unexplained (left camera, outline edges excluded)",
                 x=0.01, ha="left", fontsize=8.2, y=1.02)
    return fig


# ---------------------------------------------------------------------------------------------
# 08 convergence
# ---------------------------------------------------------------------------------------------
def fig_convergence(D, model):
    H, ns = D["history"], D["n_stage1"]
    R, t = D["R"], D["t"]
    dpf = R @ model["dock_point"] + t
    dnf = R @ model["dock_normal"]
    it = np.arange(1, len(H) + 1)
    tags = [h.get("tag") for h in H]
    bounds = [i for i in range(len(H) - 1) if tags[i] != tags[i + 1]]      # stage changes
    names = {6.0: "σ6", 3.5: "σ3.5", 2.0: "σ2", "fine": "sharp"}
    dp = np.array([np.linalg.norm(h["R"] @ model["dock_point"] + h["t"] - dpf) for h in H])
    dn = np.array([np.degrees(np.arccos(np.clip((h["R"] @ model["dock_normal"]) @ dnf, -1, 1))) for h in H])
    fig, axs = plt.subplots(2, 3, figsize=(W, 4.2), gridspec_kw=dict(hspace=0.55, wspace=0.38))
    series = [
        ("(a) edge residual [px]", [("median |r|", [h["median_abs_px"] for h in H], BLUE), (r"robust $\sigma$", [h["sigma_edge_px"] for h in H], ORANGE)], False),
        ("(b) edge samples used", [("left+right", [h["n_edge"] for h in H], BLUE)], False),
        ("(c) rotation step [deg]", [("step", [max(h["step_deg"], 1e-5) for h in H], BLUE)], True),
        ("(d) translation step [mm]", [("step", [max(h["step_mm"], 1e-5) for h in H], BLUE)], True),
        ("(e) docking point to final [mm]", [("", np.maximum(dp, 1e-4), BLUE)], True),
        ("(f) docking normal to final [deg]", [("", np.maximum(dn, 1e-4), BLUE)], True),
    ]
    for ax, (ttl, ss, lg) in zip(axs.ravel(), series):
        for lab, y, col in ss:
            y = np.asarray(y, float)
            n_ = len(it) - 1 if ttl.startswith(("(e)", "(f)")) else len(it)     # the last point is zero by definition
            ax.plot(it[:n_], y[:n_], "-o", ms=2.5, color=col, label=lab or None)
        if lg:
            ax.set_yscale("log")
        for b in bounds:
            ax.axvline(b + 0.5, color=AXIS, lw=0.8)
        ax.set_xlabel("iteration")
        _title(ax, ttl)
        if len(ss) > 1:
            ax.legend(fontsize=6.5)
    yt = axs[0, 1].get_ylim()[1]
    edges = [-0.5] + bounds + [len(H) - 1]
    for a_, b_ in zip(edges[:-1], edges[1:]):
        axs[0, 1].text((a_ + b_) / 2 + 1, yt, names.get(tags[int(b_)] if tags[int(b_)] in names else tags[int(a_ + 1)], ""), fontsize=6, color=INK2, va="top", ha="center")
    fig.suptitle("Step 7, Levenberg-Marquardt on edge + stereo-point residuals, coarse-to-fine: blurred gradient images (sigma 6, 3.5, 2 px), then sharp",
                 x=0.01, ha="left", fontsize=8.2, y=0.97)
    return fig


# ---------------------------------------------------------------------------------------------
# 09 residuals
# ---------------------------------------------------------------------------------------------
def fig_residuals(D, model, box):
    obs, r_edge, r_surf, sobs = D["obs"], D["r_edge"], D["r_surf"], D["sobs"]
    n_l = len(obs[0]["idx"])
    rl, rr = r_edge[:n_l], r_edge[n_l:]
    u0, v0, u1, v1 = box
    fig = plt.figure(figsize=(W, 5.4))
    gs = fig.add_gridspec(2, 2, hspace=0.42, wspace=0.28)
    ax = fig.add_subplot(gs[0, 0])
    bins = np.linspace(-4, 4, 41)
    ax.hist(rl, bins=bins, histtype="step", color=BLUE, lw=1.4, label=f"left: median |r| {np.median(np.abs(rl)):.2f} px")
    ax.hist(rr, bins=bins, histtype="step", color=ORANGE, lw=1.4, label=f"right: median |r| {np.median(np.abs(rr)):.2f} px")
    x = np.linspace(-4, 4, 200)
    s = pl.mad_sigma(r_edge)
    ax.plot(x, len(r_edge) / 2 * (bins[1] - bins[0]) / (s * np.sqrt(2 * np.pi)) * np.exp(-0.5 * (x / s) ** 2), color=MUTED, lw=0.9, label=rf"Gaussian, robust $\sigma$ = {s:.2f} px")
    ax.set_xlabel("edge residual r [px] (along the edge normal)")
    ax.set_ylabel("CAD edge samples")
    ax.legend(fontsize=6.5)
    _title(ax, "(a) CAD edge to image edge (search window \u00b12 px)")
    ax = fig.add_subplot(gs[0, 1])
    ax.hist(r_surf, bins=np.linspace(-4, 4, 33), color=BLUE, edgecolor="white", lw=0.4)
    ax.axvline(0, color=INK2, lw=0.8)
    ax.set_xlabel("signed distance of a stereo point to the CAD surface [mm]")
    ax.set_ylabel("stereo points")
    _title(ax, f"(b) {len(r_surf)} stereo points: rms {np.sqrt(np.mean(r_surf ** 2)):.2f} mm")
    ax = fig.add_subplot(gs[1, 0])
    _img(ax, D["L"], box)
    p = obs[0]["p"]
    sc = ax.scatter(p[:, 0], p[:, 1], c=np.abs(rl), s=3, cmap="Blues", vmin=0, vmax=2.5, lw=0)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("|r| [px]", fontsize=7)
    cb.ax.tick_params(labelsize=6.5)
    _title(ax, "(c) where the edge residuals are (left image)")
    ax = fig.add_subplot(gs[1, 1])
    _img(ax, D["L"], box)
    uv = D["m"][D["cand"]][sobs["pt"], :2]
    sc = ax.scatter(uv[:, 0], uv[:, 1], c=r_surf, s=16, cmap="RdBu_r", vmin=-2.5, vmax=2.5, edgecolor=INK2, linewidth=0.3)
    cb = fig.colorbar(sc, ax=ax, fraction=0.045, pad=0.02)
    cb.set_label("signed distance [mm]\n(red: point in front of the CAD)", fontsize=6.5)
    cb.ax.tick_params(labelsize=6.5)
    _title(ax, "(d) where the stereo-point residuals are")
    fig.suptitle("Step 7, residuals at the solution", x=0.01, ha="left", fontsize=9, y=0.95)
    return fig


# ---------------------------------------------------------------------------------------------
# 10 before / after
# ---------------------------------------------------------------------------------------------
def fig_before_after(D, model, box):
    cam, shape = D["cam"], D["L"].shape
    R0, t0, R, t = D["R0"], D["t0"], D["R"], D["t"]
    dp = pl.project((R @ model["dock_point"] + t)[None], cam)[0]
    z = 85
    zbox = (int(dp[0] - z), int(dp[1] - z), int(dp[0] + z), int(dp[1] + z))
    fig, axs = plt.subplots(1, 3, figsize=(W, 2.75), gridspec_kw=dict(wspace=0.25))
    for ax, (Rx, tx, col, ttl, bx) in zip(axs, ((R0, t0, ORANGE, "(a) plate pose (step 5)", box), (R, t, AQUA, "(b) final pose (step 7)", box), (None, None, None, "(c) zoom at the docking point", zbox))):
        _img(ax, D["L"], bx)
        if Rx is not None:
            segs, _ = _segments(Rx, tx, model, cam, shape, 0.0)
            ax.add_collection(LineCollection(segs, colors=col, linewidths=0.5))
        else:
            for Rx_, tx_, col_ in ((R0, t0, ORANGE), (R, t, AQUA)):
                segs, _ = _segments(Rx_, tx_, model, cam, shape, 0.0)
                ax.add_collection(LineCollection(segs, colors=col_, linewidths=0.9))
            ax.plot(dp[0], dp[1], "+", color=RED, ms=9, mew=1.4)
        if bx is not box or Rx is not R0:
            ax.set_ylabel("")
        _title(ax, ttl)
    h = [plt.Line2D([], [], color=ORANGE, lw=1.5, label="plate pose: stereo points only"),
         plt.Line2D([], [], color=AQUA, lw=1.5, label="final pose: + CAD edges in both images")]
    fig.legend(handles=h, loc="lower center", ncol=2, fontsize=6.8, bbox_to_anchor=(0.5, -0.03))
    dd = np.linalg.norm((R @ model["dock_point"] + t) - (R0 @ model["dock_point"] + t0))
    fig.suptitle(f"Step 7, what the edge refinement changed: {pl.rot_angle_deg(R @ R0.T):.2f} deg rotation, docking point moved {dd:.1f} mm", x=0.01, ha="left", fontsize=8.5, y=1.02)
    return fig


# ---------------------------------------------------------------------------------------------
# 11 uncertainty
# ---------------------------------------------------------------------------------------------
def _ellipse(ax, C2, ctr, k, **kw):
    w, V = np.linalg.eigh(C2)
    ang = np.degrees(np.arctan2(V[1, 1], V[0, 1]))
    ax.add_patch(Ellipse(ctr, 2 * k * np.sqrt(w[1]), 2 * k * np.sqrt(w[0]), angle=ang, fill=False, **kw))


def fig_uncertainty(D, model, block_sizes=(5, 10, 20, 40, 80, 150)):
    R, t, cam = D["R"], D["t"], D["cam"]
    split, Cp = D["split"], D["C_dock"]
    dp = R @ model["dock_point"] + t
    fig = plt.figure(figsize=(W, 5.4))
    gs = fig.add_gridspec(2, 2, hspace=0.5, wspace=0.55)
    ax = fig.add_subplot(gs[0, 0])
    dL = D["RL"] @ model["dock_point"] + D["tL"]
    dR = D["RR"] @ model["dock_point"] + D["tR"]
    c2 = Cp[np.ix_([0, 2], [0, 2])]
    for k, ls in ((1, "-"), (3, ":")):
        _ellipse(ax, c2, (0, 0), k, ec=BLUE, lw=1.1, ls=ls)
    ax.plot(0, 0, "o", color=BLUE, ms=5, label=r"fit (ellipses: formal 1$\sigma$, 3$\sigma$)")
    ax.plot(dL[0] - dp[0], dL[2] - dp[2], "s", color=AQUA, ms=5, label="left image only")
    ax.plot(dR[0] - dp[0], dR[2] - dp[2], "D", color=ORANGE, ms=5, label="right image only")
    lim = max(1.0, 1.4 * max(abs(dL[0] - dp[0]), abs(dL[2] - dp[2]), abs(dR[0] - dp[0]), abs(dR[2] - dp[2])))
    ax.set_xlim(-lim, lim)
    ax.set_ylim(-lim, lim)
    ax.set_aspect("equal")
    ax.set_xlabel("dX [mm]")
    ax.set_ylabel("dZ [mm] (depth)")
    ax.legend(fontsize=6, loc="lower right", handletextpad=0.2)
    _title(ax, "(a) docking point, top view, rel. to fit")
    ax = fig.add_subplot(gs[0, 1])
    sn = D["sigma_normal_deg"]
    vals = [sn[1], sn[0], split["dock_normal_diff_deg"], split["rotation_diff_deg"]]
    labs = [r"formal 1$\sigma$ minor", r"formal 1$\sigma$ major", "left-only vs right-only\n(normal)", "left-only vs right-only\n(body rotation)"]
    y = np.arange(4)[::-1]
    ax.barh(y, vals, color=[BLUE, BLUE, ORANGE, ORANGE], height=0.55)
    ax.set_yticks(y)
    ax.set_yticklabels(labs, fontsize=6.5)
    for yy, v in zip(y, vals):
        ax.text(v + max(vals) * 0.01, yy, f"{v:.2f} deg", va="center", fontsize=6.5, color=INK2)
    ax.set_xlabel("deg")
    ax.grid(False)
    ax.grid(axis="x")
    _title(ax, "(b) docking normal: statistical vs consistency")
    # block-size sensitivity
    sp, sn_l = [], []
    for bs in block_sizes:
        C, _ = pl.pose_covariance(R, t, model, cam, D["grads"], P=D["Pc"], block_mm=bs)
        sp.append(np.sqrt(np.trace(pl.propagate_point(C, R, model["dock_point"]))))
        sn_l.append(pl.propagate_direction(C, R, model["dock_normal"])[1][0])
    ax = fig.add_subplot(gs[1, 0])
    ax.plot(block_sizes, sp, "-o", ms=3, color=BLUE)
    ax.axhline(split["dock_point_diff_norm_mm"], color=ORANGE, lw=1)
    ax.text(block_sizes[0], split["dock_point_diff_norm_mm"] * 0.95, "left-only vs right-only", color=ORANGE, fontsize=6.5, va="top")
    ax.axvline(D["cfg"]["cov_block_mm"], color=AXIS, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("error-correlation block size [mm]")
    ax.set_ylabel(r"formal $\sigma$, docking point [mm]")
    ax.set_ylim(0, None)
    _title(ax, "(c) formal sigma vs assumed correlation")
    ax = fig.add_subplot(gs[1, 1])
    ax.plot(block_sizes, sn_l, "-o", ms=3, color=BLUE)
    ax.axhline(split["dock_normal_diff_deg"], color=ORANGE, lw=1)
    ax.text(block_sizes[0], split["dock_normal_diff_deg"] * 0.95, "left-only vs right-only", color=ORANGE, fontsize=6.5, va="top")
    ax.axvline(D["cfg"]["cov_block_mm"], color=AXIS, lw=0.8)
    ax.set_xscale("log")
    ax.set_xlabel("error-correlation block size [mm]")
    ax.set_ylabel(r"formal $\sigma$, normal [deg]")
    ax.set_ylim(0, None)
    _title(ax, "(d) same for the docking normal")
    fig.suptitle("Step 8, uncertainty: the formal sigma is far below the left/right disagreement, so the real error is systematic",
                 x=0.01, ha="left", fontsize=8.5, y=0.96)
    return fig


# ---------------------------------------------------------------------------------------------
# 12 docking
# ---------------------------------------------------------------------------------------------
def fig_docking(D, model):
    from mpl_toolkits.mplot3d.art3d import Line3DCollection
    R, t, cam, shape = D["R"], D["t"], D["cam"], D["L"].shape
    Td, dock = D["T_dock"], D["dock"]
    dp, dn = Td[:3, 3], Td[:3, 2]
    sd = np.sqrt(np.diag(D["C_dock"]))
    sn = D["sigma_normal_deg"]
    fig = plt.figure(figsize=(W, 6.4))
    gs = fig.add_gridspec(2, 2, hspace=0.3, wspace=0.3)
    # (a) image with pocket and docking frame
    ax = fig.add_subplot(gs[0, 0])
    p0 = pl.project(dp[None], cam)[0]
    z = 140
    bx = (int(p0[0] - z), int(p0[1] - z), int(p0[0] + z), int(p0[1] + z))
    bx = (max(bx[0], 0), max(bx[1], 0), min(bx[2], shape[1]), min(bx[3], shape[0]))
    _img(ax, D["L"], bx)
    segs, _ = _segments(R, t, model, cam, shape, 0.0)
    ax.add_collection(LineCollection(segs, colors=AQUA, linewidths=0.45, alpha=0.9))
    hy, hz = model["dock_size"][0] / 2, model["dock_size"][1] / 2
    corners = np.array([model["dock_point"] + [0, sy * hy, sz * hz] for sy, sz in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pc = pl.project(corners @ R.T + t, cam)
    hidden = dock["facing_cos"] <= 0
    ax.add_patch(Polygon(pc, closed=True, fill=False, ec=YELLOW, lw=1.2 if hidden else 1.4, ls=(0, (3, 2)) if hidden else "-"))
    if hidden:
        ax.text(0.02, 0.03, "docking face turned away from the camera:\npocket is on the hidden side (dashed)", transform=ax.transAxes,
                fontsize=6.3, color="white", va="bottom", bbox=dict(fc="black", ec="none", alpha=0.6, pad=2))
    for ax_i, col, ln, lab in ((0, ORANGE, 30, r"$x_D$"), (1, VIOLET, 30, r"$y_D$"), (2, RED, 30, r"$z_D = n$")):
        e = pl.project(np.array([dp, dp + ln * Td[:3, ax_i]]), cam)
        ax.annotate("", xy=e[1], xytext=e[0], arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6, shrinkA=0, shrinkB=0))
        ax.text(e[1][0] + 3, e[1][1] - 3, lab, color=col, fontsize=7.5, fontweight="bold", clip_on=True)
    ax.plot(p0[0], p0[1], "o", color=RED, ms=4)
    _title(ax, "(a) pocket (yellow) and docking frame")
    # (b) top view
    ax = fig.add_subplot(gs[0, 1])
    _box_top_view(ax, R, t, model, color=MUTED, lw=0.9, dock_color=ORANGE)
    xs = np.array([0.0, cam["baseline"]])
    ax.plot(xs, [0, 0], "^", color=INK, ms=6)
    ax.text(0, -14, "left IR", ha="center", fontsize=6.5, color=INK2)
    ax.text(cam["baseline"], -14, "right IR", ha="center", fontsize=6.5, color=INK2)
    fov = np.arctan2(cam["cx"], cam["fx"])
    for s in (-1, 1):
        ax.plot([0, s * 330 * np.tan(fov)], [0, 330], color=GRID, lw=0.8)
    ax.annotate("", xy=(dp[0] + 60 * dn[0], dp[2] + 60 * dn[2]), xytext=(dp[0], dp[2]), arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.8))
    ax.plot(dp[0], dp[2], "o", color=RED, ms=4)
    ax.plot([0, dp[0]], [0, dp[2]], color=BLUE, lw=0.8, ls="-")
    ax.text(dp[0] / 2 + 6, dp[2] / 2 - 6, f"range {dock['range_mm']:.0f} mm", color=BLUE, fontsize=6.8, ha="left", va="top",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    ax.text(dp[0] + 70 * dn[0], dp[2] + 70 * dn[2], f"n (Y: {dn[1]:+.2f})", color=RED, fontsize=6.8, ha="center", va="center",
            bbox=dict(fc="white", ec="none", alpha=0.8, pad=1))
    ax.set_aspect("equal")
    ax.set_xlim(-130, 300)
    ax.set_ylim(-30, 340)
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Z [mm]")
    _title(ax, "(b) top view, docking face shaded")
    # (c) CAD view
    ax = fig.add_subplot(gs[1, 0], projection="3d")
    S = model["edge_seg"]
    ax.add_collection3d(Line3DCollection(S[:, :, [0, 2, 1]] * [1, 1, 1], colors=MUTED, linewidths=0.25, alpha=0.8))
    dpm = model["dock_point"]
    for vec, col, ln in ((np.array([0, 1, 0.0]), ORANGE, 40), (np.array([0, 0, -1.0]), VIOLET, 40), (np.array([-1, 0, 0.0]), RED, 60)):
        ax.quiver(dpm[0], dpm[2], dpm[1], *(ln * vec[[0, 2, 1]]), color=col, lw=1.8, arrow_length_ratio=0.15)
    cam_m = R.T @ (-t)
    d_ray = dpm - cam_m
    cam_show = dpm - d_ray / np.linalg.norm(d_ray) * 90
    ax.plot([cam_show[0], dpm[0]], [cam_show[2], dpm[2]], [cam_show[1], dpm[1]], color=BLUE, lw=1)
    ax.plot([cam_show[0]], [cam_show[2]], [cam_show[1]], "^", color=BLUE, ms=6)
    h = model["half"]
    ax.set_xlim(-h[0] - 80, h[0] + 10)
    ax.set_ylim(-h[2] - 20, h[2] + 20)
    ax.set_zlim(-h[1] - 20, h[1] + 20)
    ax.set_box_aspect((1.0, 0.55, 0.65))
    ax.view_init(elev=18, azim=-150)
    ax.tick_params(labelsize=5.5, pad=-4)
    ax.set_xlabel("x model", fontsize=6.5, labelpad=-8)
    ax.set_ylabel("z model", fontsize=6.5, labelpad=-8)
    ax.set_zlabel("y model (rails)", fontsize=6.5, labelpad=-8)
    _title(ax, "(c) CAD, docking frame, line of sight")
    # (d) numbers
    ax = fig.add_subplot(gs[1, 1])
    ax.axis("off")
    rows = [
        ("docking point", f"({dp[0]:.1f}, {dp[1]:.1f}, {dp[2]:.1f}) mm"),
        (r"   formal 1$\sigma$", f"({sd[0]:.2f}, {sd[1]:.2f}, {sd[2]:.2f}) mm"),
        ("docking normal n", f"({dn[0]:.3f}, {dn[1]:.3f}, {dn[2]:.3f})"),
        (r"   formal 1$\sigma$ tilt", f"{sn[0]:.2f} / {sn[1]:.2f} deg"),
        ("left vs right fit", f"{D['split']['dock_point_diff_norm_mm']:.2f} mm / {D['split']['dock_normal_diff_deg']:.2f} deg"),
        ("range", f"{dock['range_mm']:.1f} mm"),
        ("bearing (az, el)", f"({dock['bearing_deg'][0]:.1f}, {dock['bearing_deg'][1]:.1f}) deg"),
        ("faces camera (cos)", f"{dock['facing_cos']:.2f} ({'yes' if dock['facing_cos'] > 0 else 'no'})"),
        ("approach angle", f"{dock['approach_angle_deg']:.1f} deg"),
        ("camera in dock frame", f"({dock['camera_in_dock_mm'][0]:.0f}, {dock['camera_in_dock_mm'][1]:.0f}, {dock['camera_in_dock_mm'][2]:.0f}) mm"),
        ("lateral offset", f"{dock['lateral_offset_mm']:.0f} mm"),
        ("roll / pitch / yaw", f"({dock['roll_pitch_yaw_deg'][0]:.0f}, {dock['roll_pitch_yaw_deg'][1]:.0f}, {dock['roll_pitch_yaw_deg'][2]:.0f}) deg"),
    ]
    for i, (a, b) in enumerate(rows):
        y = 1 - (i + 0.5) / len(rows)
        ax.text(0.0, y, a, fontsize=7, color=INK2, va="center", transform=ax.transAxes)
        ax.text(1.0, y, b, fontsize=7, color=INK, va="center", ha="right", transform=ax.transAxes)
        ax.plot([0, 1], [1 - (i + 1) / len(rows)] * 2, color=GRID, lw=0.5, transform=ax.transAxes, clip_on=False)
    _title(ax, "(d) result")
    fig.suptitle(f"Step 9, docking vector and docking-frame pose, pair {D['name']}", x=0.01, ha="left", fontsize=9, y=0.95)
    return fig


# ---------------------------------------------------------------------------------------------
def all_figures(D, model, folder):
    """Make every per-pair figure, returns the list of written files."""
    box = _sat_box(D, model)
    jobs = [("01_input", lambda: fig_input(D, model)),
            ("02_corners", lambda: fig_corners(D, model, box)),
            ("03_matching", lambda: fig_matching(D, model, box)),
            ("04_points_3d", lambda: fig_points_3d(D, model, box)),
            ("05_plates", lambda: fig_plates(D, model, box)),
            ("06_hypotheses", lambda: fig_hypotheses(D, model)),
            ("07_recall", lambda: fig_recall(D, model, box)),
            ("08_convergence", lambda: fig_convergence(D, model)),
            ("09_residuals", lambda: fig_residuals(D, model, box)),
            ("10_before_after", lambda: fig_before_after(D, model, box)),
            ("11_uncertainty", lambda: fig_uncertainty(D, model)),
            ("12_docking", lambda: fig_docking(D, model))]
    files = []
    for name, f in jobs:
        files += _save(f(), folder, name)
    return files
