"""
CubeSat 6-DoF pose and docking frame from one IR stereo pair - SIMPLE version (2026-11-29).

Run with no arguments (VS Code play button): processes every left_XXX.png / right_XXX.png pair in
captures/ next to this script. Optional: --pair 066 (one pair), --no-plots.

Steps 1-6 are the same as in cubesat_pose.py (cubesat_pose_lib.py, own numpy code):
  1 Shi-Tomasi corners in the left image
  2 ZNCC matching along the rectified rows + left/right check
  3 triangulation, DBSCAN from the nearest point -> points on the satellite
  4 sequential RANSAC -> 2-3 perpendicular plates (within 10 deg)
  5 24 orientation hypotheses (signed permutations) with their own translation from the plate offsets
    and an LM on the point-to-plate distances; with 2 plates the box is slid along the unseen axis
The new, simple middle part (cubesat_simple_lib.py):
  6 image edges: own Gaussian + Sobel gradient, non-maximum suppression, threshold
    CAD edges: STL mesh edges with a dihedral angle > 35 deg (cubesat_model.py)
  7 every hypothesis: short alignment of its CAD edges to the image edges (same for all 24), then
    score = precision * recall in [0, 1]; the highest score wins, its aligned pose is the final pose
    (a longer alignment of the winner changed the docking point by < 0.25 mm on all pairs, so it was dropped)
  8 docking frame: docking point, normal, range, approach angle (cubesat_pose_lib.docking_frame)

Outputs (results_simple/):
  <pair>/scores.csv           the 24 hypotheses: faces, precision, recall, score (sorted)
  <pair>/scores_table.tex     the same as a LaTeX table
  <pair>/overlay.png          left | right image with the final CAD edges and the docking normal
  <pair>/pose.json            pose, docking frame, scores, timing
  summary.csv / summary.tex   one line per pair; if captures/verified_orientation.json exists, the
                              rank of the correct hypothesis (checked by eye) and the margin
Report figures: make_simple_figures.py.
"""
import argparse
import csv
import glob
import json
import os
import time

import cv2
import numpy as np

import cubesat_model as cm
import cubesat_pose_lib as pl
import cubesat_simple_lib as sl

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURES = os.path.join(HERE, "captures")
RESULTS = os.path.join(HERE, "results_simple")
VERIFIED = os.path.join(CAPTURES, "verified_orientation.json")

CFG = dict(
    corners=dict(quality=0.01, min_dist=6, max_n=2500, border=12),
    stereo=dict(half=7, dmin=20, dmax=480, min_zncc=0.8, min_unique=0.05, excl=3, lr_tol=1.0),
    dbscan=dict(eps=25.0, min_pts=4, min_size=10, min_width=6.0),       # mm
    region_radius=145.0,                                                # mm, half diagonal + half face
    faces=dict(thresh=2.0, min_pts=6, max_cos=0.17, max_extent=165.0),  # plates within 10 deg of perpendicular
    free_shift=dict(range_mm=20.0, step_mm=4.0),                        # unseen axis (only 2 plates)
    align_iters=10,                                                     # step 7: short alignment of every hypothesis
)


# ----------------------------------------------------------------------------------------------
def all_pairs():
    pairs = []
    for lp in sorted(glob.glob(os.path.join(CAPTURES, "left_*.png"))):
        b = os.path.basename(lp)
        if b.count("_") != 1:                       # left_007_pose.png etc. are outputs, not inputs
            continue
        rp = os.path.join(CAPTURES, "right_" + b[len("left_"):])
        if os.path.isfile(rp):
            pairs.append((b[len("left_"):-4], lp, rp))
    return pairs


def stereo_points(L, Rimg, cam):
    """Steps 1-3: corners, stereo matches, 3D points, the points on the satellite."""
    pts = pl.pick_corners(pl.shi_tomasi(L), **CFG["corners"])
    m, st, _ = pl.match_corners_status(L, Rimg, pts, **CFG["stereo"])
    P = pl.triangulate(m, cam)
    seed = pl.dbscan_nearest(P, **CFG["dbscan"])
    cand = pl.region_around(P, seed, CFG["region_radius"]) if seed.any() else seed
    return pts, m, st, P, cand


def plates(P, cand):
    """Step 4: up to three perpendicular plates; label[i] = plate of point i (-1 = none)."""
    idx = np.nonzero(cand)[0]
    normals, lab = pl.find_faces(P[idx], **CFG["faces"])
    label = -np.ones(len(P), int)
    label[idx] = lab
    return normals, label


def hypotheses(P, label, normals, cand, model, cam, ims):
    """Step 5: the 24 box orientations, each with its translation from the plates (plate pose)."""
    A = pl.frame_from_normals(normals)
    nf = len(normals)
    out = []
    for G in pl.axis_rotations():
        R, t, faces = pl.hypothesis_pose(P, label, A, G, model, nf, cand)
        R, t, _ = pl.refine_planes_lm(P, label, R, t, faces)
        lab2, _ = pl.assign_points(P, cand, R, t, model, faces)
        R, t, _ = pl.refine_planes_lm(P, lab2, R, t, faces)
        if nf == 2:                                  # unseen axis: slide the box, the edge score decides
            a = np.cross(normals[0], normals[1])
            fs = CFG["free_shift"]
            shifts = np.arange(-fs["range_mm"], fs["range_mm"] + 1e-6, fs["step_mm"])
            s = max(shifts, key=lambda s: sl.edge_fit(R, t + s * a, model, cam, ims)["score"])
            t = t + s * a
        out.append(dict(G=G, R0=R, t0=t, faces=[f["name"] for f in faces]))
    return out


def score_all(hyps, model, cam, ims):
    """Step 7: the same short alignment for every hypothesis, then its score."""
    for h in hyps:
        h["fit0"] = sl.edge_fit(h["R0"], h["t0"], model, cam, ims)
        R, t, _ = sl.refine_chamfer(h["R0"], h["t0"], model, cam, ims, iters=CFG["align_iters"])
        h.update(R=R, t=t, **sl.edge_fit(R, t, model, cam, ims))
    return sorted(hyps, key=lambda h: -h["score"])


def short(names):
    return " ".join(n.split()[0] for n in names)


def correct_index(hyps, name):
    """Index of the correct hypothesis (checked by eye, captures/verified_orientation.json) or None."""
    if not os.path.isfile(VERIFIED):
        return None
    v = json.load(open(VERIFIED)).get(name)
    if v is None:
        return None
    Rv = np.array(v["R"])
    ang = [pl.rot_angle_deg(h["R"] @ Rv.T) for h in hyps]
    k = int(np.argmin(ang))
    return k if ang[k] < 20.0 else None


def draw_overlay(L, Rimg, R, t, model, cam, dock, lines):
    out = []
    for ci, img in enumerate((L, Rimg)):
        c = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        vis, p, _ = sl.visible_cad(R, t, model, cam, img.shape, ci)
        for u, v in p:
            cv2.circle(c, (int(round(u)), int(round(v))), 1, (60, 220, 60), -1)
        s = np.array([pl.cam_shifts(cam)[ci], 0.0, 0.0])
        a, b = pl.project(np.array([dock[0] - s, dock[0] + 60.0 * dock[1] - s]), cam)
        cv2.arrowedLine(c, tuple(int(x) for x in a), tuple(int(x) for x in b), (40, 40, 230), 3, cv2.LINE_AA, tipLength=0.2)
        out.append(c)
    img = np.hstack(out)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return img


def scores_table_tex(name, hyps, k_true):
    rows = []
    for i, h in enumerate(hyps):
        mark = r" $\checkmark$" if i == k_true else ""
        f = " / ".join(f"${x.split()[0]}$" for x in h["faces"])
        rows.append(f"    {i + 1} & {f}{mark} & {h['precision']:.3f} & {h['recall']:.3f} & {h['score']:.3f} \\\\")
    return "\n".join([
        r"\begin{table}[htbp]", r"  \centering", r"  \small",
        rf"  \caption{{Scores of the 24 orientation hypotheses on pair {name}, sorted by the score. "
        r"The faces are the model faces assigned to plates 1, 2 (and 3). $\checkmark$ marks the correct orientation.}",
        rf"  \label{{tab:cubesat_scores_{name}}}",
        r"  \begin{tabular}{rlccc}", r"    \hline",
        r"    Rank & Faces of the plates & Precision $p$ & Recall $r$ & Score $p\,r$ \\", r"    \hline",
        *rows, r"    \hline", r"  \end{tabular}", r"\end{table}", ""])


# ----------------------------------------------------------------------------------------------
def run(name, lp, rp, model, verbose=True):
    say = print if verbose else (lambda *a, **k: None)
    T = {}
    L = cv2.imread(lp, cv2.IMREAD_GRAYSCALE)
    Rimg = cv2.imread(rp, cv2.IMREAD_GRAYSCALE)
    cam = pl.load_camera(None, os.path.join(HERE, f"camera_{L.shape[0]}.json"), height=L.shape[0])
    D = dict(name=name, L=L, R_img=Rimg, cam=cam)
    say(f"\n=== pair {name}")

    t0 = time.time()
    pts, m, st, P, cand = stereo_points(L, Rimg, cam)
    normals, label = plates(P, cand)
    T["steps 1-4"] = time.time() - t0
    D.update(pts=pts, m=m, P=P, cand=cand, normals=normals, label=label)
    say(f"1-4  {st['corners']} corners, {st['matched']} matches, {int(cand.sum())} on the satellite, {len(normals)} plates")
    if len(normals) < 2:
        say("     fewer than 2 plates -> no pose")
        return None, D

    t0 = time.time()
    ims = [sl.image_edges(L), sl.image_edges(Rimg)]
    T["image edges"] = time.time() - t0
    t0 = time.time()
    hyps = hypotheses(P, label, normals, cand, model, cam, ims)
    T["hypotheses"] = time.time() - t0
    t0 = time.time()
    hyps = score_all(hyps, model, cam, ims)
    T["scores"] = time.time() - t0
    best, second = hyps[0], hyps[1]
    margin = best["score"] / max(second["score"], 1e-9)
    k_true = correct_index(hyps, name)
    D.update(ims=ims, hyps=hyps, margin=margin, k_true=k_true)
    say(f"5-7  best {short(best['faces']):12s} score {best['score']:.3f} (p {best['precision']:.3f}, r {best['recall']:.3f}); "
        f"2nd {short(second['faces'])} {second['score']:.3f}; best/2nd {margin:.2f}"
        + ("" if k_true is None else f"; correct one is rank {k_true + 1}"))

    R, t, hist = best["R"], best["t"], []                              # the aligned winner is the final pose
    fit = sl.edge_fit(R, t, model, cam, ims)
    Td, dock = pl.docking_frame(R, t, model)
    dp, dn = Td[:3, 3], Td[:3, 2]
    D.update(R=R, t=t, R0=best["R0"], t0=best["t0"], hist=hist, fit=fit, T_dock=Td, dock=dock)
    say(f"7    final score {fit['score']:.3f} after {CFG['align_iters']} alignment iterations; moved "
        f"{np.linalg.norm(t - best['t0']):.1f} mm / {pl.rot_angle_deg(R @ best['R0'].T):.2f} deg from the plate pose")
    say(f"8    docking point ({dp[0]:.1f}, {dp[1]:.1f}, {dp[2]:.1f}) mm, normal ({dn[0]:.3f}, {dn[1]:.3f}, {dn[2]:.3f}), "
        f"range {dock['range_mm']:.0f} mm, approach {dock['approach_angle_deg']:.0f} deg, "
        f"{'faces the camera' if dock['facing_cos'] > 0 else 'turned away'}")

    out_dir = os.path.join(RESULTS, name)
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, "scores.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["rank", "faces", "precision", "recall", "score", "score_before_alignment", "correct"])
        for i, h in enumerate(hyps):
            w.writerow([i + 1, short(h["faces"]), f"{h['precision']:.4f}", f"{h['recall']:.4f}", f"{h['score']:.4f}",
                        f"{h['fit0']['score']:.4f}", "" if k_true is None else int(i == k_true)])
    open(os.path.join(out_dir, "scores_table.tex"), "w").write(scores_table_tex(name, hyps, k_true))
    lines = [f"pair {name}: {len(normals)} plates, faces {short(best['faces'])}",
             f"score {fit['score']:.3f} (p {fit['precision']:.2f}, r {fit['recall']:.2f}), best/2nd {margin:.2f}",
             f"dock ({dp[0]:.0f}, {dp[1]:.0f}, {dp[2]:.0f}) mm  n ({dn[0]:.2f}, {dn[1]:.2f}, {dn[2]:.2f})  range {dock['range_mm']:.0f} mm"]
    cv2.imwrite(os.path.join(out_dir, "overlay.png"), draw_overlay(L, Rimg, R, t, model, cam, (dp, dn), lines))
    res = dict(pair=name, version="simple", R_model_to_cam=R.round(7).tolist(), t_mm=t.round(3).tolist(),
               plates=len(normals), faces=best["faces"], score=fit, margin=margin,
               rank_of_correct=None if k_true is None else k_true + 1,
               hypotheses=[dict(faces=h["faces"], precision=h["precision"], recall=h["recall"], score=h["score"],
                                score_plate_pose=h["fit0"]["score"]) for h in hyps],
               moved_from_plate_pose_mm=float(np.linalg.norm(t - best["t0"])),
               moved_from_plate_pose_deg=pl.rot_angle_deg(R @ best["R0"].T),
               T_cam_dock=Td.round(6).tolist(), dock_point_mm=dp.round(3).tolist(), dock_normal=dn.round(6).tolist(),
               docking=dock, timing_s={k: round(v, 2) for k, v in T.items()})
    json.dump(res, open(os.path.join(out_dir, "pose.json"), "w"), indent=2)
    return res, D


def write_summary(rows):
    os.makedirs(RESULTS, exist_ok=True)
    with open(os.path.join(RESULTS, "summary.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pair", "plates", "faces", "centre_distance_mm", "best_score", "second_score", "best_over_second", "rank_of_correct",
                    "correct_score", "best_wrong_score", "dock_x", "dock_y", "dock_z", "range_mm", "approach_deg"])
        for r in rows:
            w.writerow([r[k] for k in ("pair", "plates", "faces", "dist", "best", "second", "margin", "rank", "s_true", "s_wrong",
                                       "dx", "dy", "dz", "range", "approach")])
    tex = [r"\begin{table}[htbp]", r"  \centering", r"  \small",
           r"  \caption{Orientation choice on all test pairs. Rank: place of the correct orientation (checked by eye) "
           r"among the 24 hypotheses. Margin: score of the correct orientation divided by the best wrong one.}",
           r"  \label{tab:cubesat_scores_all}", r"  \begin{tabular}{llccccc}", r"    \hline",
           r"    Pair & Faces of the plates & Distance & Rank & Correct score & Best wrong score & Margin \\",
           r"    & & [mm] & & & & \\", r"    \hline"]
    for r in rows:
        if r["rank"] == "":
            continue
        m = r["s_true"] / max(r["s_wrong"], 1e-9)
        faces = " / ".join(f"${x}$" for x in r["faces"].split())
        tex.append(f"    {r['pair']} & {faces} & {r['dist']:.0f} & {r['rank']} & {r['s_true']:.3f} & {r['s_wrong']:.3f} & {m:.2f} \\\\")
    tex += [r"    \hline", r"  \end{tabular}", r"\end{table}", ""]
    open(os.path.join(RESULTS, "summary.tex"), "w").write("\n".join(tex))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--pair", help="only this pair, e.g. 066")
    ap.add_argument("--no-plots", action="store_true", help="(kept for symmetry; figures: make_simple_figures.py)")
    a = ap.parse_args()
    t0 = time.time()
    model = cm.build_model()
    pairs = [p for p in all_pairs() if a.pair in (None, p[0])]
    print(f"model: {len(model['edge_pts'])} CAD edge samples; {len(pairs)} pair(s)")
    rows = []
    for name, lp, rp in pairs:
        res, D = run(name, lp, rp, model)
        if res is None:
            continue
        hyps, k = D["hyps"], D["k_true"]
        s_true = hyps[k]["score"] if k is not None else float("nan")
        s_wrong = max(h["score"] for i, h in enumerate(hyps) if i != k) if k is not None else float("nan")
        dp = res["dock_point_mm"]
        rows.append(dict(pair=name, plates=res["plates"], faces=" ".join(x.split()[0] for x in res["faces"]),
                         best=f"{hyps[0]['score']:.4f}", second=f"{hyps[1]['score']:.4f}", margin=f"{res['margin']:.3f}",
                         rank="" if k is None else k + 1, s_true=s_true, s_wrong=s_wrong,
                         dx=dp[0], dy=dp[1], dz=dp[2], range=round(res["docking"]["range_mm"], 1),
                         dist=float(np.linalg.norm(res["t_mm"])),
                         approach=round(res["docking"]["approach_angle_deg"], 1)))
    if a.pair is None:
        write_summary(rows)
        ranked = [r for r in rows if r["rank"] != ""]
        ok = sum(r["rank"] == 1 for r in ranked)
        print(f"\ncorrect orientation ranked first in {ok} of {len(ranked)} verified pairs; "
              f"results in {os.path.relpath(RESULTS, HERE)}/  ({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
