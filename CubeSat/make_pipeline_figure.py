"""Pipeline diagram of the CubeSat 6-DoF pose estimation (same style as the Rubik's cube pipeline figure).
Run without arguments: writes figures/pipeline_cubesat.pdf and .png next to this script."""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.serif": ["DejaVu Serif"]})
HERE = os.path.dirname(os.path.abspath(__file__))
FILL, EDGE = "#e8e8f8", "#3b3b8f"
GREY, PEACH = "#ececec", "#fdf1e6"

fig, ax = plt.subplots(figsize=(6.6, 11.2))
ax.set_xlim(0, 66)
ax.set_ylim(0, 112)
ax.axis("off")
CX, W = 38.0, 30.0


def box(cx, y, w, h, title, body, fill=FILL, ec=EDGE, ls="-", num=None, fs=6.8):
    ax.add_patch(FancyBboxPatch((cx - w / 2, y - h), w, h, boxstyle="square,pad=0", fc=fill, ec=ec, lw=0.9, ls=ls))
    head = f"{num}  {title}" if num else title
    ax.text(cx, y - 1.3, head, ha="center", va="top", fontsize=fs + 0.8, fontweight="bold")
    ax.text(cx, y - 3.5, body, ha="center", va="top", fontsize=fs, linespacing=1.25)


def arrow(x, y0, y1, label=None, x2=None):
    ax.annotate("", xy=(x2 if x2 is not None else x, y1), xytext=(x, y0), arrowprops=dict(arrowstyle="-|>", lw=0.8, color="black", mutation_scale=6))
    if label:
        ax.text(x + 1.0, (y0 + y1) / 2, label, fontsize=5.8, style="italic", va="center", ha="left")


steps = [
    ("Input", None, "Rectified grayscale IR stereo pair $I_L$, $I_R$", GREY, "#444444", 8.5),
    ("Feature Detection", 1, "Shi–Tomasi $\\lambda_{\\min}$ of the structure tensor, NMS", FILL, EDGE, 8.5),
    ("Stereo Correspondence", 2, "ZNCC row search, uniqueness\nand left–right check, sub-pixel $d$", FILL, EDGE, 10.5),
    ("Triangulation", 3, "$Z=f_x B/d$ and back-projection\nthrough the left camera", FILL, EDGE, 10.5),
    ("Object Isolation", 4, "DBSCAN from the nearest point, $\\varepsilon=25$ mm", FILL, EDGE, 8.5),
    ("Plate Fitting", 5, "Sequential RANSAC planes, perpendicular\nto each other, up to 3 visible plates", FILL, EDGE, 10.5),
    ("Orientation Hypotheses", 6, "24 axis permutations of the plate normals,\nper-face plate offsets, $\\mathbf{R}_0$ (SVD), $\\mathbf{T}_0$", FILL, EDGE, 10.5),
    ("Hypothesis Ranking", 7, "Coarse-to-fine edge LM of the top 6 candidates;\nscore = precision × recall of CAD feature edges", FILL, EDGE, 10.5),
    ("Pose Refinement", 8, "LM on CAD-edge residuals of both cameras and\nstereo-point-to-surface residuals; analytic Jacobian,\nz-buffer occlusion, blurred-gradient pyramid\n($\\sigma$ = 6, 3.5, 2 px, sharp), Huber → Tukey", FILL, EDGE, 17.0),
    ("Uncertainty", 9, "Cluster-robust (sandwich) covariance,\n$1\\sigma$ of the docking point and normal;\nleft-only vs right-only fit", FILL, EDGE, 13.0),
    ("Docking Frame", 10, "$\\mathbf{T}_{cam}^{dock}$: point, normal $\\mathbf{n}=-X$, axes;\nrange, bearing, approach angle,\nlateral offset, roll/pitch/yaw", FILL, EDGE, 13.0),
]
labels = [
    "$I_L$, $I_R$", "corners $(u,v)$", "matches $(u,v,d)$, statistics", "3D points $\\mathbf{P}_i$ [mm]",
    "points on the satellite", "plate normals, labels", "24 poses $\\mathbf{R}_0,\\mathbf{T}_0$", "best pose (+ margin)",
    "$\\mathbf{R},\\mathbf{T}$, residuals", "$\\mathbf{C}$ (6×6)",
]
y = 109.0
pos = {}
for i, (t, n, b, f, e, h) in enumerate(steps):
    box(CX, y, W + (4 if n in (7, 8) else 0), h, t, b, fill=f, ec=e, num=n)
    pos[i] = (y, h)
    if i < len(steps) - 1:
        arrow(CX, y - h, y - h - 2.6, labels[i])
    y -= h + 2.6

# side boxes
yc = pos[3][0] - 1.5
box(10.5, yc, 17.5, 10.0, "Camera parameters", "$f_x,f_y,c_x,c_y,B$\n(camera_800.json)", fill=PEACH, ec="#d9822b", ls=(0, (3, 2)), fs=6.2)
ax.annotate("", xy=(CX - W / 2, yc - 5), xytext=(19.3, yc - 5), arrowprops=dict(arrowstyle="-|>", lw=0.8, ls="--", mutation_scale=6))
ym = pos[6][0] - 1.0
box(10.5, ym, 17.5, 19.0, "CubeSat model", "STL (13736 tri.),\nmm, sharp edges\n> 35°, 6 distinct\nfaces, docking\npoint and normal\n(cubesat_model.py)", fill=PEACH, ec="#d9822b", ls=(0, (3, 2)), fs=6.0)
for k in (6, 7, 8):
    yy = pos[k][0] - pos[k][1] / 2
    xr = CX - (W + (4 if k in (7, 8) else 0)) / 2
    ax.annotate("", xy=(xr, yy), xytext=(19.3, yy) if False else (19.3 + 0, yy), arrowprops=dict(arrowstyle="-|>", lw=0.8, ls="--", mutation_scale=6)) if k == 6 else None
ax.plot([10.5, 10.5], [ym - 19.0, pos[8][0] - pos[8][1] / 2], ls=(0, (3, 2)), color="black", lw=0.8)
ax.annotate("", xy=(CX - (W + 4) / 2, pos[8][0] - pos[8][1] / 2), xytext=(10.5, pos[8][0] - pos[8][1] / 2), arrowprops=dict(arrowstyle="-|>", lw=0.8, ls="--", mutation_scale=6))

# outputs
yo = pos[10][0] - pos[10][1] - 6.0
ax.plot([CX, CX], [yo + 6.0, yo + 3.2], color="black", lw=0.8)
ax.plot([CX - 14.5, CX + 14.5], [yo + 3.2, yo + 3.2], color="black", lw=0.8)
ho = 14.0
box(CX - 14.5, yo, 25.5, ho, "Image *_pose.png", "$I_L$, $I_R$ with the CAD edges\n(per camera), docking frame\narrows (normal, rail axis)", fill=GREY, ec="#444444", fs=6.0)
box(CX + 14.5, yo, 25.5, ho, "Data *_pose.json", "$\\mathbf{R},\\mathbf{T}$ [mm], docking point,\nnormal, axes, range, rpy, $1\\sigma$,\nhypotheses, fit statistics", fill=GREY, ec="#444444", fs=6.0)
box(CX, yo - ho - 2.5, 55.0, 7.5, "figures/<pair>/ (12 per pair, PNG + PDF)", "01 input · 02 corners · 03 matching · 04 3D points · 05 plates · 06 hypotheses\n07 edge recall · 08 convergence · 09 residuals · 10 before/after · 11 uncertainty · 12 docking",
    fill=GREY, ec="#444444", fs=5.4)
for xx in (CX - 14.5, CX + 14.5):
    ax.annotate("", xy=(xx, yo), xytext=(xx, yo + 3.2), arrowprops=dict(arrowstyle="-|>", lw=0.8, mutation_scale=6))
ax.set_ylim(yo - ho - 2.5 - 7.5 - 1.0, 112)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"pipeline_cubesat.{ext}"), dpi=200, bbox_inches="tight")
print("saved figures/pipeline_cubesat.pdf/.png")
