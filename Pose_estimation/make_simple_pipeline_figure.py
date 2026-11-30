"""Pipeline diagram of the SIMPLE CubeSat method (cubesat_simple.py), same style as make_pipeline_figure.py.
Run without arguments: writes figures/pipeline_cubesat_simple.pdf and .png next to this script."""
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
    ("Edge Extraction", 7, "Image: Gaussian + Sobel gradient, NMS, threshold;\nCAD: STL mesh edges with dihedral angle > 35°", FILL, EDGE, 10.5),
    ("Alignment and Scoring", 8, "Every hypothesis: 10 Gauss–Newton steps moving its\nCAD edges onto the image edges, then score\n$s$ = precision × recall $\\in [0,1]$; highest wins", FILL, EDGE, 12.0),
    ("Docking Frame", 9, "$\\mathbf{T}_{cam}^{dock}$: point, normal $\\mathbf{n}=-X$, axes;\nrange, facing and approach angle", FILL, EDGE, 10.5),
]
labels = [
    "$I_L$, $I_R$", "corners $(u,v)$", "matches $(u,v,d)$, statistics", "3D points $\\mathbf{P}_i$ [mm]",
    "points on the satellite", "plate normals, labels", "24 poses $\\mathbf{R}_0,\\mathbf{T}_0$", "edge maps, CAD edges",
    "best pose $\\mathbf{R},\\mathbf{T}$, 24 scores",
]
y = 109.0
pos = {}
for i, (t, n, b, f, e, h) in enumerate(steps):
    box(CX, y, W + (6 if n in (7, 8) else 0), h, t, b, fill=f, ec=e, num=n)
    pos[i] = (y, h)
    if i < len(steps) - 1:
        arrow(CX, y - h, y - h - 2.6, labels[i])
    y -= h + 2.6

# side boxes
yc = pos[3][0] - 1.5
box(10.5, yc, 17.5, 10.0, "Camera parameters", "$f_x,f_y,c_x,c_y,B$\n(camera_800.json)", fill=PEACH, ec="#d9822b", ls=(0, (3, 2)), fs=6.2)
ax.annotate("", xy=(CX - W / 2, yc - 5), xytext=(19.3, yc - 5), arrowprops=dict(arrowstyle="-|>", lw=0.8, ls="--", mutation_scale=6))
ym = pos[7][0] - 1.0
box(9.6, ym, 16.0, 19.0, "CubeSat model", "STL (13736 tri.),\nmm, sharp edges\n> 35°, 6 distinct\nfaces, docking\npoint and normal\n(cubesat_model.py)", fill=PEACH, ec="#d9822b", ls=(0, (3, 2)), fs=6.0)
for k in (7, 8, 9):
    yy = pos[k][0] - pos[k][1] / 2
    xr = CX - (W + (6 if k in (7, 8, 9) else 0)) / 2
    ax.annotate("", xy=(xr, yy), xytext=(17.6, yy), arrowprops=dict(arrowstyle="-|>", lw=0.8, ls="--", mutation_scale=6)) if k == 7 else None
ax.annotate("", xy=(CX - (W + 6) / 2, ym - 16.5), xytext=(17.6, ym - 16.5), arrowprops=dict(arrowstyle="-|>", lw=0.8, ls="--", mutation_scale=6))

# outputs
yo = pos[9][0] - pos[9][1] - 6.0
ax.plot([CX, CX], [yo + 6.0, yo + 3.2], color="black", lw=0.8)
ax.plot([CX - 14.5, CX + 14.5], [yo + 3.2, yo + 3.2], color="black", lw=0.8)
ho = 11.0
box(CX - 14.5, yo, 25.5, ho, "Image overlay.png", "$I_L$, $I_R$ with the CAD edges\n(per camera) and the\ndocking normal", fill=GREY, ec="#444444", fs=6.0)
box(CX + 14.5, yo, 25.5, ho, "Data pose.json, scores.csv", "$\\mathbf{R},\\mathbf{T}$ [mm], docking point,\nnormal, axes, range,\nthe 24 scores", fill=GREY, ec="#444444", fs=6.0)
for xx in (CX - 14.5, CX + 14.5):
    ax.annotate("", xy=(xx, yo), xytext=(xx, yo + 3.2), arrowprops=dict(arrowstyle="-|>", lw=0.8, mutation_scale=6))
ax.set_ylim(yo - ho - 1.0, 112)
os.makedirs(os.path.join(HERE, "figures"), exist_ok=True)
for ext in ("pdf", "png"):
    fig.savefig(os.path.join(HERE, "figures", f"pipeline_cubesat_simple.{ext}"), dpi=200, bbox_inches="tight")
print("saved figures/pipeline_cubesat_simple.pdf/.png")
