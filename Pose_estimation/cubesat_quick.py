"""
Quick 6-DoF pose of the CubeSat on a few selected stereo pairs + a clean CAD overlay figure.

Run with no arguments (VS Code play button). For every pair in PAIRS (captures/left_XXX.png +
right_XXX.png) it runs the full pose pipeline of cubesat_pose.py WITHOUT the debug figures, then draws
    captures/<XXX>_cad.png : left IR frame | zoom on the satellite, with
        - the CAD model rendered semi-transparently in the found pose (own painter's-algorithm render,
          back faces culled, Lambert shading), its visible edges in green
        - the docking pocket outline (orange) and the docking normal (red arrow, 70 mm)
        - the docking frame axes: x = rail axis (yellow), y (cyan)
        - a text box with the pose, docking point, normal, range, approach angle and fit quality
Optional: --pairs 046 048 ... (any pair names), --all (every pair in captures/).
cv2 is used only for reading images and drawing; all geometry is our own numpy code.
"""
import argparse
import glob
import os
import time

import cv2
import numpy as np

import cubesat_model as cm
import cubesat_pose as cp
import cubesat_pose_lib as pl

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURES = os.path.join(HERE, "captures")
# SWITCH HERE: the pairs to process by default (picked from the 2026-11-16 series: docking face from
# several sides, the opposite sides, two distances; 068/069 = same pose, different light)
PAIRS = ["046", "048", "052", "057", "060", "066", "068", "069"]

CAD_BGR = np.array([200, 160, 60], float)       # render colour (BGR, light blue)
EDGE_BGR = (80, 255, 80)
POCKET_BGR = (0, 165, 255)
NORMAL_BGR = (40, 40, 255)
ALPHA = 0.40                                     # opacity of the rendered CAD


def render_cad(shape, R, t, cam, T, N):
    """Shaded render of the STL triangles in pose (R, t): painter's algorithm (far to near) with
    back-face culling, Lambert shading (light from the camera, slightly from above).
    Returns BGR image and mask of covered pixels."""
    H, W = shape
    Tc = T @ R.T + t                                       # (n,3,3) vertices in the camera frame
    Nc = N @ R.T
    C = Tc.mean(1)
    front = np.einsum("ij,ij->i", Nc, C) < 0
    Tc, Nc, C = Tc[front], Nc[front], C[front]
    order = np.argsort(-C[:, 2])                           # far first
    to_light = np.array([-0.3, -0.5, -1.0])               # towards the camera, a bit up and left
    to_light /= np.linalg.norm(to_light)
    shade = 0.35 + 0.65 * np.clip(Nc @ to_light, 0, 1)
    uv = pl.project(Tc.reshape(-1, 3), cam).reshape(-1, 3, 2)
    img = np.zeros((H, W, 3), np.uint8)
    mask = np.zeros((H, W), np.uint8)
    for i in order:
        poly = np.round(uv[i] * 16).astype(np.int32)        # 4 fractional bits for smooth edges
        col = tuple(int(c) for c in CAD_BGR * shade[i])
        cv2.fillConvexPoly(img, poly, col, cv2.LINE_AA, 4)
        cv2.fillConvexPoly(mask, poly, 255, cv2.LINE_8, 4)
    return img, mask


def arrow3d(img, a, b, cam, col, thick, scale=1.0, head=0.22):
    p = np.round(pl.project(np.array([a, b]), cam) * scale).astype(int)
    cv2.arrowedLine(img, tuple(p[0]), tuple(p[1]), (0, 0, 0), thick + 3, cv2.LINE_AA, tipLength=head)
    cv2.arrowedLine(img, tuple(p[0]), tuple(p[1]), col, thick, cv2.LINE_AA, tipLength=head)


def draw_pair(name, L, res, model, cam, T, N, elapsed):
    R = np.array(res["R_model_to_cam"])
    t = np.array(res["t_mm"])
    H, W = L.shape
    base = cv2.cvtColor(L, cv2.COLOR_GRAY2BGR)
    cad, mask = render_cad(L.shape, R, t, cam, T, N)
    m = (mask > 0)[..., None]
    over = np.where(m, (base * (1 - ALPHA) + cad * ALPHA).astype(np.uint8), base)

    # visible CAD edges as short anti-aliased strokes (left camera occlusion test)
    vis = pl.visible_edges_cam(R, t, model, cam, L.shape, 0.0)
    X = model["edge_pts"][vis] @ R.T + t
    D = model["edge_dir"][vis] @ R.T
    a = pl.project(X - 0.55 * D, cam)
    b = pl.project(X + 0.55 * D, cam)
    for p, q in zip(np.round(a * 16).astype(int), np.round(b * 16).astype(int)):
        cv2.line(over, tuple(p), tuple(q), EDGE_BGR, 1, cv2.LINE_AA, 4)

    # docking pocket outline, docking point, normal, docking frame
    dp = np.array(res["dock_point_mm"])
    dn = np.array(res["dock_normal"])
    dx = np.array(res["dock_x_axis"])
    dy = np.array(res["dock_y_axis"])
    hy, hz = model["dock_size"][0] / 2, model["dock_size"][1] / 2
    rect = np.array([dp + sx * hy * dx + sy * hz * dy for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))])
    pr = np.round(pl.project(rect, cam) * 16).astype(np.int32)
    facing = res["dock_facing_cos"] > 0
    if facing:
        cv2.polylines(over, [pr], True, (0, 0, 0), 5, cv2.LINE_AA, 4)
        cv2.polylines(over, [pr], True, POCKET_BGR, 2, cv2.LINE_AA, 4)
        arrow3d(over, dp, dp + 30 * dx, cam, (0, 230, 255), 2)
        arrow3d(over, dp, dp + 30 * dy, cam, (255, 230, 0), 2)
        arrow3d(over, dp, dp + 70 * dn, cam, NORMAL_BGR, 3)
        c = tuple(np.round(pl.project(dp, cam)[0]).astype(int))
        cv2.circle(over, c, 6, (255, 255, 255), -1, cv2.LINE_AA)
        cv2.circle(over, c, 4, NORMAL_BGR, -1, cv2.LINE_AA)
    else:
        # docking face on the hidden side: only the normal, thin and darker, from the hidden point
        arrow3d(over, dp, dp + 70 * dn, cam, (60, 60, 170), 2)
        c = pl.project(dp + 70 * dn, cam)[0]
        cv2.putText(over, "dock (hidden side)", (int(c[0]) + 6, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(over, "dock (hidden side)", (int(c[0]) + 6, int(c[1])), cv2.FONT_HERSHEY_SIMPLEX, 0.5,
                    (200, 200, 255), 1, cv2.LINE_AA)

    # zoom window around the satellite (+ the arrow tip)
    ys, xs = np.nonzero(mask)
    tip = pl.project(dp + 70 * dn, cam)[0]
    x0, x1 = min(xs.min(), tip[0]) - 40, max(xs.max(), tip[0]) + 40
    y0, y1 = min(ys.min(), tip[1]) - 40, max(ys.max(), tip[1]) + 40
    side = max(x1 - x0, y1 - y0)
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
    x0, y0 = int(np.clip(cx - side / 2, 0, max(W - side, 0))), int(np.clip(cy - side / 2, 0, max(H - side, 0)))
    side = int(min(side, W - x0, H - y0))
    zoom = cv2.resize(over[y0:y0 + side, x0:x0 + side], (800, 800), interpolation=cv2.INTER_CUBIC)
    full = over.copy()
    cv2.rectangle(full, (x0, y0), (x0 + side, y0 + side), (255, 255, 255), 2)
    full = cv2.resize(full, (1280, 800))
    fig = np.hstack([full, zoom])

    # text box
    d = res["docking"]
    u = res["uncertainty"]
    f = res["fit"]
    rpy = d["roll_pitch_yaw_deg"]
    lines = [
        f"pair {name}   faces seen: {', '.join(res['plates_seen'])}   (orientation best/2nd {res['best_over_second']:.2f})",
        f"satellite centre t = ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) mm   docking frame roll/pitch/yaw = "
        f"({rpy[0]:.1f}, {rpy[1]:.1f}, {rpy[2]:.1f}) deg",
        f"docking point = ({dp[0]:.1f}, {dp[1]:.1f}, {dp[2]:.1f}) mm   normal = ({dn[0]:.3f}, {dn[1]:.3f}, {dn[2]:.3f})   "
        f"range {d['range_mm']:.0f} mm   approach angle {d['approach_angle_deg']:.0f} deg"
        + ("" if facing else "  (docking face turned away)"),
        f"fit: {f['n_edge']} edge samples, median {f['edge_median_abs_px']:.2f} px, stereo points {f['surface_rms_mm']:.2f} mm rms;"
        f"   L-only vs R-only: {u['split_left_right'].get('dock_point_diff_norm_mm', float('nan')):.2f} mm;   {elapsed:.1f} s",
        "green: visible CAD edges   blue: CAD surface   orange: docking pocket   red: docking normal (70 mm)   "
        "yellow/cyan: docking x/y",
    ]
    bar = np.full((34 + 30 * len(lines), fig.shape[1], 3), 255, np.uint8)
    for i, s in enumerate(lines):
        cv2.putText(bar, s, (16, 34 + 30 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.68, (20, 20, 20), 1, cv2.LINE_AA)
    return np.vstack([fig, bar])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pairs", nargs="+")
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    names = ([cp.pair_name(lp) for lp, _ in cp.all_pairs()] if a.all else a.pairs or PAIRS)
    model = cm.build_model()
    T, N, _ = cm.read_stl(cm.STL_PATH)
    T = T - model["centre_stl"]
    for name in names:
        lp = os.path.join(CAPTURES, f"left_{name}.png")
        if not os.path.isfile(lp):
            lp = os.path.join(CAPTURES, f"{name}_ir_left.png")
        rp = cp.right_of(lp)
        if not (os.path.isfile(lp) and rp and os.path.isfile(rp)):
            print(f"{name}: pair not found, skipped")
            continue
        t0 = time.time()
        res, _ = cp.run(lp, rp, model, plots=False, verbose=False)
        el = time.time() - t0
        if not res:
            print(f"{name}: no pose")
            continue
        L = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
        cam = pl.load_camera(None, os.path.join(HERE, f"camera_{L.shape[0]}.json"))
        out = os.path.join(CAPTURES, f"{name}_cad.png")
        cv2.imwrite(out, draw_pair(name, L, res, model, cam, T, N, el))
        dp, dn = res["dock_point_mm"], res["dock_normal"]
        print(f"{name}: {el:5.1f} s  faces {res['plates_seen']}  dock ({dp[0]:.1f}, {dp[1]:.1f}, {dp[2]:.1f}) mm  "
              f"n ({dn[0]:.3f}, {dn[1]:.3f}, {dn[2]:.3f})  -> {os.path.basename(out)}")


if __name__ == "__main__":
    main()
