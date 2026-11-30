"""Report figure for the precision p (step 7): the visible CAD feature edge samples of the chosen and of the
second-best hypothesis on the left IR image, coloured by their edge support s_i. No arguments needed."""
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap

import cubesat_model as cm
import cubesat_plots as cplt
import cubesat_pose as cp
import cubesat_pose_lib as pl

HERE = os.path.dirname(os.path.abspath(__file__))
PAIR = "066"
plt.rcParams.update({"font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
                     "axes.formatter.use_mathtext": True, "font.size": 13,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
CMAP = LinearSegmentedColormap.from_list("rg", ["#e34948", "#ff9f1c", "#1baf7a"])


def support(c, model, D, ci=0):
    """s_i of the visible feature edge samples in camera ci (as in pl.precision_recall)."""
    g, cam = D["grads"][ci], D["cam"]
    shift = pl.cam_shifts(cam)[ci]
    vis = pl.visible_edges_cam(c["R"], c["t"], model, cam, g["shape"], shift)
    f = vis[model["feature"][vis]]
    X = model["edge_pts"][f] @ c["R"].T + c["t"]
    Dd = model["edge_dir"][f] @ c["R"].T
    p, n = pl._edge_2d(X, Dd, cam, shift)
    gx, gy = pl.bilinear(g["gx"], p[:, 0], p[:, 1]), pl.bilinear(g["gy"], p[:, 0], p[:, 1])
    mag = np.hypot(gx, gy)
    s = np.minimum(mag / g["scale"], 1.0) * np.abs(gx * n[:, 0] + gy * n[:, 1]) / (mag + 1e-9)
    w = model["edge_len"][f]
    return p, s, float((w * s).sum() / w.sum())


def panel(D, box, p, s, name, out):
    u0, v0, u1, v1 = box
    h = 4.0
    fig = plt.figure(figsize=(h * (u1 - u0) / (v1 - v0), h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(D["L"][v0:v1, u0:u1], cmap="gray", vmin=0, vmax=255, extent=(u0, u1, v1, v0))
    o = np.argsort(-s)                                  # low support drawn last (on top)
    ax.scatter(p[o, 0], p[o, 1], c=s[o], cmap=CMAP, vmin=0, vmax=1, s=4, linewidths=0)
    ax.set_xlim(u0, u1); ax.set_ylim(v1, v0); ax.axis("off")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=250)
    plt.close(fig)


def recall_panel(D, box, d, name, out):
    u0, v0, u1, v1 = box
    bu, bv = d["box"][0], d["box"][1]
    h = 4.0
    fig = plt.figure(figsize=(h * (u1 - u0) / (v1 - v0), h))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.imshow(D["L"][v0:v1, u0:u1], cmap="gray", vmin=0, vmax=255, extent=(u0, u1, v1, v0), alpha=0.75)
    fv, fu = np.nonzero(d["feature_edges"])
    ax.scatter(fu + bu, fv + bv, s=0.6, c="#2a78d6", linewidths=0)             # projected CAD feature edges
    ev, eu = np.nonzero(d["edges"] & ~d["explained"])
    ax.scatter(eu + bu, ev + bv, s=2.2, c="#e34948", linewidths=0)             # unexplained image edges
    xv, xu = np.nonzero(d["explained"])
    ax.scatter(xu + bu, xv + bv, s=2.2, c="#1baf7a", linewidths=0)             # explained image edges
    ax.set_xlim(u0, u1); ax.set_ylim(v1, v0); ax.axis("off")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"{name}.{ext}"), dpi=250)
    plt.close(fig)


def recall_legend(out):
    from matplotlib.lines import Line2D
    fig = plt.figure(figsize=(6.4, 0.45))
    h = [Line2D([], [], ls="", marker="o", ms=6, color=c) for c in ("#1baf7a", "#e34948", "#2a78d6")]
    fig.legend(h, ["Explained image edge", "Unexplained image edge", "Projected CAD feature edge"],
               loc="center", ncol=3, frameon=False, fontsize=11, handletextpad=0.3, columnspacing=1.2)
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"cubesat_s3e_recall_legend.{ext}"), dpi=250)
    plt.close(fig)


def colorbar(out):
    fig = plt.figure(figsize=(4.2, 0.75))
    ax = fig.add_axes([0.05, 0.55, 0.9, 0.25])
    cb = fig.colorbar(plt.cm.ScalarMappable(cmap=CMAP, norm=plt.Normalize(0, 1)), cax=ax, orientation="horizontal")
    cb.set_label(r"Edge support $s_i$")
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(out, f"cubesat_s3c_colorbar.{ext}"), dpi=250)
    plt.close(fig)


def main():
    model = cm.build_model()
    _, D = cp.run(os.path.join(HERE, "captures", f"left_{PAIR}.png"),
                  os.path.join(HERE, "captures", f"right_{PAIR}.png"), model, plots=False, verbose=False)
    box = cplt._sat_box(D, model, pad=25)
    # zoom on the docking face, where the two hypotheses differ most
    c0 = D["cands"][0]
    dp = pl.project((c0["R"] @ model["dock_point"] + c0["t"])[None], D["cam"])[0]
    zb = (int(dp[0] - 150), int(dp[1] - 175), int(dp[0] + 150), int(dp[1] + 175))
    out = os.path.join(HERE, "figures", f"report_{PAIR}")
    os.makedirs(out, exist_ok=True)
    for c, name in ((D["cands"][0], "cubesat_s3c_support_chosen"), (D["cands"][1], "cubesat_s3d_support_second")):
        p, s, pl_ = support(c, model, D)
        panel(D, box, p, s, name, out)
        panel(D, zb, p, s, name + "_zoom", out)
        print(f"{name}: {len(s)} samples (left image), weighted mean s = {pl_:.3f}, "
              f"share s>0.5 = {np.mean(s > 0.5):.2f}, precision (both cams) = {c.get('precision', float('nan'))}")
        # recall: image edge pixels inside the silhouette, explained (near a CAD feature edge) or not
        dbg = []
        pr, rc = pl.precision_recall(c["R"], c["t"], model, D["cam"], D["grads"], D["emaps"], debug=dbg)
        d = dbg[0]                                        # left camera
        recall_panel(D, zb, d, name.replace("support", "recall") + "_zoom", out)
        print(f"   recall (both cams) = {rc:.3f}, left-image edge pixels {d['edges'].sum()}, explained {d['explained'].sum()}")
    colorbar(out)
    recall_legend(out)


if __name__ == "__main__":
    main()
