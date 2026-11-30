"""
CubeSat 6-DoF pose and docking vector from the D455 IR stereo pair, model-based (measured CAD:
models/DTU_CubeSat.STL). Version 2 (2026-11-15), the first version is kept in v1/.

Run with no arguments (VS Code play button): processes every pair in captures/ next to this script
    <stamp>_ir_left.png + <stamp>_ir_right.png   or   left_XXX.png + right_XXX.png
Optional: --left PATH [--right PATH], --no-plots

Pipeline (algorithms in cubesat_pose_lib.py, numpy only; cv2 only reads images and draws, matplotlib
only in cubesat_plots.py for the figures):
  1 Shi-Tomasi corners (left image)
  2 ZNCC row matching + left/right check
  3 triangulation, DBSCAN from the nearest point -> points on the satellite
  4 sequential RANSAC -> 2-3 roughly perpendicular plates
  5 24 orientation hypotheses: the plates give R up to the axis order; every hypothesis gets its
    translation from the plates and the CAD plate offsets, LM on point-to-plate distances, and a
    first score (support of its visible CAD edges by the image gradients)
  6 the best TOP_K hypotheses are refined on the image edges (coarse-to-fine: blurred gradient
    images sigma 6 / 3.5 / 2 px, then sharp) and ranked by precision x recall of the
    FEATURE edges (pocket, holes, chips) in both images                                   [v2]
  7 final refinement of the winner: Levenberg-Marquardt on                              [v2]
      - CAD edge -> image edge distances (px) in the left AND the right image, each camera with its
        own occlusion test
      - stereo point -> CAD surface distances (mm)
    both weighted by their measured noise, Huber / Tukey robust weights
  8 uncertainty: cluster-robust covariance of the 6 pose parameters -> 1-sigma of the docking point
    and normal; left-only vs right-only fit as an independent consistency check         [v2]
  9 output: pose of the body, full 6-DoF pose of the docking interface (docking frame), docking
    point + normal (the docking vector), range, bearing, approach angle, lateral offset  [v2]
Outputs
  captures/<stem>_pose.png / _pose.json     overlay (left | right) and all numbers
  figures/<name>/NN_*.png (+ .pdf)          one figure per step, for the report (PLOTS = True)
After this script run cubesat_evaluate.py for the comparison over all pairs.
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

import cubesat_model as cm
import cubesat_pose_lib as pl

HERE = os.path.dirname(os.path.abspath(__file__))
CAPTURES = os.path.join(HERE, "captures")
FIGURES = os.path.join(HERE, "figures")
# SWITCH HERE: CAMERA = 720 or 800 forces camera_<n>.json, None picks camera_<image height>.json
CAMERA = None
# SWITCH HERE: PLOTS = False skips the per-step figures (about 3x faster)
PLOTS = True

CFG = dict(
    corners=dict(quality=0.01, min_dist=6, max_n=2500, border=12),
    stereo=dict(half=7, dmin=20, dmax=480, min_zncc=0.8, min_unique=0.05, excl=3, lr_tol=1.0),
    dbscan=dict(eps=25.0, min_pts=4, min_size=10, min_width=6.0),       # mm (sparse points on metal plates)
    region_radius=145.0,                                                # mm, half diagonal + half face
    faces=dict(thresh=2.0, min_pts=6, max_cos=0.35, max_extent=165.0),  # mm, -, cos(70 deg), face diagonal
    free_shift=dict(range_mm=20.0, step_mm=2.0),                       # unseen axis (only 2 plates)
    top_k=6,                                                            # hypotheses refined in step 6
    min_in_box=0.75,                                                    # step 6: share of the points inside the box
    pyramid=pl.PYRAMID,                                                 # step 7: (gradient sigma, search range px, max iterations)
    rank_pyramid=tuple((s, r, 6) for s, r, _ in pl.PYRAMID),            # step 6: same stages, few iterations (fast ranking)
    fine_refine=dict(schedule=(3, 2), max_iter=8),                      # step 6: sharp images, short
    final_refine=dict(schedule=(3, 2), max_iter=30),                    # step 7: sharp images, until convergence
    cov_block_mm=20.0,                                                  # step 8: block size of the sandwich
)
FACE_BGR = [(214, 120, 42), (52, 104, 235), (122, 175, 27)]            # blue, orange, aqua (BGR)


def right_of(left_path):
    d, b = os.path.split(left_path)
    if "_ir_left" in b:
        return os.path.join(d, b.replace("_ir_left", "_ir_right"))
    if b.startswith("left_"):
        return os.path.join(d, "right_" + b[len("left_"):])
    return None


def pair_name(left_path):
    """Short name of a pair for folders and tables: left_007.png -> 007, <stamp>_ir_left.png -> <stamp>."""
    b = os.path.splitext(os.path.basename(left_path))[0]
    if b.endswith("_ir_left"):
        return b[:-len("_ir_left")]
    return b[len("left_"):] if b.startswith("left_") else b


def all_pairs():
    lefts = sorted(glob.glob(os.path.join(CAPTURES, "*_ir_left.png")) +
                   [p for p in glob.glob(os.path.join(CAPTURES, "left_*.png")) if not p.endswith("_pose.png")])
    pairs = []
    for lp in lefts:
        rp = right_of(lp)
        if rp and os.path.isfile(rp):
            pairs.append((lp, rp))
        else:
            print(f"skipping {os.path.basename(lp)}: no matching right image")
    if not pairs:
        raise SystemExit(f"no left/right pairs in {CAPTURES}")
    return pairs


def choose_orientation(P, label, normals, cand, model, cam, grads):
    """Step 5: all 24 axis hypotheses, each with its own translation, plate LM and first edge score."""
    A = pl.frame_from_normals(normals)
    nf = len(normals)
    hyps = []
    for G in pl.axis_rotations():
        R, t, faces = pl.hypothesis_pose(P, label, A, G, model, nf, cand)
        R, t, _ = pl.refine_planes_lm(P, label, R, t, faces)
        lab2, in_box = pl.assign_points(P, cand, R, t, model, faces)
        R, t, res = pl.refine_planes_lm(P, lab2, R, t, faces)
        shifts = [0.0]
        if nf == 2:                                        # slide along the unseen axis, edges decide
            fs = CFG["free_shift"]
            shifts = np.arange(-fs["range_mm"], fs["range_mm"] + 1e-6, fs["step_mm"])
        a_free = np.cross(normals[0], normals[1]) if nf == 2 else np.zeros(3)
        vis = pl.visible_edges(R, t, model, cam, grads[0]["shape"])   # one occlusion test per hypothesis
        best = None
        for s in shifts:
            tt = t + s * a_free
            sc, _ = pl.edge_score(R, tt, model, cam, grads, vis=vis)
            if best is None or sc > best[0]:
                best = (sc, tt)
        sc, t = best
        _, in_box = pl.assign_points(P, cand, R, t, model, faces)
        hyps.append(dict(R=R, t=t, faces=faces, edge=sc, in_box=in_box, total=sc * in_box,
                         names=[f["name"] for f in faces]))
    hyps.sort(key=lambda h: -h["total"])
    return hyps


def draw_overlay(L, Rimg, m, label, R, t, model, cam, lines):
    """Left | right overlay: matched points (by plate), visible CAD edges (green, each camera with its
    own occlusion test), docking frame (red = outward normal 50 mm, yellow / cyan = in-plane axes),
    text."""
    out = []
    for ci, img in enumerate((L, Rimg)):
        shift = pl.cam_shifts(cam)[ci]
        sh = np.array([shift, 0.0, 0.0])
        im = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        vis = pl.visible_edges_cam(R, t, model, cam, L.shape, shift)
        X, D, hl = model["edge_pts"][vis], model["edge_dir"][vis], model["edge_len"][vis] / 2
        a = pl.project((X - D * hl[:, None]) @ R.T + t - sh, cam)
        b = pl.project((X + D * hl[:, None]) @ R.T + t - sh, cam)
        for p0, p1 in zip(np.round(a * 8).astype(int), np.round(b * 8).astype(int)):
            cv2.line(im, tuple(p0), tuple(p1), (60, 230, 60), 1, cv2.LINE_AA, shift=3)
        if ci == 0:
            for (u, v, d, _), k in zip(m, label):
                cv2.circle(im, (int(round(u)), int(round(v))), 3, FACE_BGR[k % 3] if k >= 0 else (150, 150, 150), -1)
        T, _ = pl.docking_frame(R, t, model)
        o = T[:3, 3] - sh
        for ax, col, ln, th in ((0, (0, 220, 255), 30, 2), (1, (255, 220, 0), 30, 2), (2, (40, 40, 240), 50, 3)):
            e = np.round(pl.project(np.array([o, o + ln * T[:3, ax]]), cam)).astype(int)
            cv2.arrowedLine(im, tuple(e[0]), tuple(e[1]), col, th, cv2.LINE_AA, tipLength=0.2)
        cv2.circle(im, tuple(np.round(pl.project(o[None], cam)[0]).astype(int)), 5, (40, 40, 240), -1)
        out.append(im)
    img = np.hstack(out)
    for i, s in enumerate(lines):
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(img, s, (10, 28 + 26 * i), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2, cv2.LINE_AA)
    return img


def run(left_path, right_path, model, plots=True, verbose=True):
    """The whole pipeline for one pair. Returns (result dict written to the json, debug dict D with
    every intermediate result for the figures), or (None, None) if no pose was found."""
    say = print if verbose else (lambda *a, **k: None)
    stem = os.path.splitext(left_path)[0]
    if stem.endswith("_ir_left"):
        stem = stem[:-len("_ir_left")]
    name = pair_name(left_path)
    L = cv2.imread(left_path, cv2.IMREAD_GRAYSCALE)
    Rimg = cv2.imread(right_path, cv2.IMREAD_GRAYSCALE)
    if L is None or Rimg is None:
        raise SystemExit(f"cannot read {left_path} / {right_path}")
    cam = pl.load_camera(stem + "_meta.json", os.path.join(HERE, f"camera_{CAMERA or L.shape[0]}.json"),
                         height=L.shape[0])
    T = {}
    D = dict(name=name, stem=stem, L=L, R_img=Rimg, cam=cam, cfg=CFG)
    say(f"\n=== {os.path.basename(stem)}  ({L.shape[1]}x{L.shape[0]}, camera from {cam['source']})")

    # 1-2 corners + stereo matches
    t0 = time.time()
    score = pl.shi_tomasi(L)
    pts = pl.pick_corners(score, **CFG["corners"])
    m, st, mdbg = pl.match_corners_status(L, Rimg, pts, **CFG["stereo"])
    T["corners+matching"] = time.time() - t0
    D.update(score=score, pts=pts, m=m, match_stats=st, match_dbg=mdbg)
    say(f"1-2  {st['corners']} corners -> {st['matched']} matches  (rejected: {st['no_peak']} no peak, "
        f"{st['low_score']} low ZNCC, {st['ambiguous']} ambiguous, {st['failed_lr']} failed L/R)")

    # 3 3D points, nearest cluster = satellite
    P = pl.triangulate(m, cam)
    seed = pl.dbscan_nearest(P, **CFG["dbscan"])
    cand = pl.region_around(P, seed, CFG["region_radius"]) if seed.any() else seed
    idx = np.nonzero(cand)[0]
    D.update(P=P, seed=seed, cand=cand)
    if len(idx) == 0:
        say("3    no cluster found")
        return None, None
    say(f"3    DBSCAN seed {seed.sum()} pts, region {len(idx)} points, Z {P[idx, 2].min():.0f}-{P[idx, 2].max():.0f} mm")

    # 4 plates
    normals, lab = pl.find_faces(P[idx], **CFG["faces"])
    label = -np.ones(len(P), int)
    label[idx] = lab
    angles = [float(np.degrees(np.arccos(abs(normals[i] @ normals[j]))))
              for i in range(len(normals)) for j in range(i + 1, len(normals))]
    plane_rms = [float(np.sqrt(np.mean(((P[label == k] - P[label == k].mean(0)) @ normals[k]) ** 2)))
                 for k in range(len(normals))]
    D.update(normals=normals, label=label, plane_angles=angles, plane_rms=plane_rms)
    say(f"4    {len(normals)} plates, points {[int((label == k).sum()) for k in range(len(normals))]}, "
        f"angles {np.round(angles, 1)} deg, rms {np.round(plane_rms, 2)} mm")
    if len(normals) < 2:
        say("     fewer than 2 plates -> no pose")
        return None, None

    # 5 24 hypotheses with a first edge score
    t0 = time.time()
    grads = [pl.gradient_image(L), pl.gradient_image(Rimg)]
    pyr = pl.gradient_pyramid([L, Rimg], CFG["pyramid"])
    emaps = [pl.edge_map(g) for g in grads]
    hyps = choose_orientation(P, label, normals, cand, model, cam, grads)
    T["hypotheses"] = time.time() - t0
    D.update(grads=grads, pyr=pyr, emaps=emaps, hyps=hyps)
    say(f"5    24 hypotheses, best first score {hyps[0]['total']:.3f} {hyps[0]['names']}, "
        f"2nd {hyps[1]['total']:.3f}, last {hyps[-1]['total']:.3f}")

    # 6 refine the best TOP_K on the image edges, rank by precision x recall of the feature edges
    t0 = time.time()
    Pc = P[cand]
    cands = []
    for k, g in enumerate(hyps[:CFG["top_k"]]):
        Rg, tg, _ = pl.refine_pose_pyramid(g["R"], g["t"], model, cam, pyr, P=Pc, stages=CFG["rank_pyramid"])
        Rg, tg, sg = pl.refine_pose(Rg, tg, model, cam, grads, P=Pc, **CFG["fine_refine"])
        prec, rec = pl.precision_recall(Rg, tg, model, cam, grads, emaps)
        _, in_box = pl.assign_points(P, cand, Rg, tg, model, g["faces"])
        sc = prec * rec * (1.0 if in_box >= CFG["min_in_box"] else 0.5)   # size check only as a gate
        cands.append(dict(rank_first=k, R=Rg, t=tg, R0=g["R"], t0=g["t"], faces=g["faces"], names=g["names"],
                          precision=prec, recall=rec, in_box=in_box, score=sc,
                          median_abs_px=sg.get("median_abs_px", float("nan"))))
        say(f"6    #{k + 1} {str([x.split()[0] for x in g['names']]):22s} precision {prec:.3f}  recall {rec:.3f}  "
            f"in box {in_box:.2f}  -> score {sc:.3f}")
    cands.sort(key=lambda c: -c["score"])
    best = cands[0]
    ratio = best["score"] / max(cands[1]["score"], 1e-9) if len(cands) > 1 else float("inf")
    T["ranking"] = time.time() - t0
    D.update(cands=cands, margin=ratio)
    say(f"6    chosen {best['names']}  (best / 2nd = {ratio:.2f})")

    # 7 final refinement of the winner until convergence
    t0 = time.time()
    hist = []                                      # the whole path from the plate pose to the solution, for the convergence figure
    Rp_, tp_, _ = pl.refine_pose_pyramid(best["R0"], best["t0"], model, cam, pyr, P=Pc, stages=CFG["pyramid"], history=hist)
    n_stage1 = len(hist)
    R, t, est = pl.refine_pose(Rp_, tp_, model, cam, grads, P=Pc, history=hist, tag="fine", **CFG["final_refine"])
    T["refinement"] = time.time() - t0
    obs0 = pl.edge_observations(best["R0"], best["t0"], model, cam, grads, CFG["pyramid"][-1][1])
    obs = pl.edge_observations(R, t, model, cam, grads, CFG["final_refine"]["schedule"][-1])
    r_edge, _ = pl.edge_residuals(R, t, model, cam, obs, jac=False)
    sobs = pl.surface_observations(Pc, R, t, model)
    r_surf, _ = pl.surface_residuals(Pc, R, t, model, sobs, jac=False)
    lab2, in_box = pl.assign_points(P, cand, R, t, model, best["faces"])
    D.update(R0=best["R0"], t0=best["t0"], R=R, t=t, est=est, history=hist, n_stage1=n_stage1, obs0=obs0, obs=obs,
             r_edge=r_edge, sobs=sobs, r_surf=r_surf, Pc=Pc, label_final=lab2, faces=best["faces"])
    med_l = float(np.median(np.abs(r_edge[:len(obs[0]["idx"])]))) if len(obs[0]["idx"]) else float("nan")
    med_r = float(np.median(np.abs(r_edge[len(obs[0]["idx"]):]))) if len(obs[1]["idx"]) else float("nan")
    rms_surf = float(np.sqrt(np.mean(r_surf ** 2))) if len(r_surf) else float("nan")
    say(f"7    {len(hist)} iterations ({'converged' if est['converged'] else 'NOT converged'}), "
        f"{est['n_edge']} edge samples (L {est['n_edge_left']}, R {est['n_edge_right']}), median |r| "
        f"{np.median(np.abs(r_edge)):.2f} px (L {med_l:.2f}, R {med_r:.2f}), sigma {est['sigma_edge_px']:.2f} px; "
        f"{len(r_surf)} stereo points on the CAD surface, rms {rms_surf:.2f} mm (sigma {pl.mad_sigma(r_surf):.2f}); "
        f"moved {np.linalg.norm(t - best['t0']):.1f} mm / {pl.rot_angle_deg(R @ best['R0'].T):.2f} deg from the plate pose")

    # 8 uncertainty
    t0 = time.time()
    C, cinfo = pl.pose_covariance(R, t, model, cam, grads, P=Pc, block_mm=CFG["cov_block_mm"])
    Cp = pl.propagate_point(C, R, model["dock_point"])
    Cn, sig_n = pl.propagate_direction(C, R, model["dock_normal"])
    Cc = pl.propagate_point(C, R, np.zeros(3))
    RL, tL, _ = pl.refine_pose(R, t, model, cam, grads, P=None, cams=(0,), **CFG["final_refine"])
    RR, tR, _ = pl.refine_pose(R, t, model, cam, grads, P=None, cams=(1,), **CFG["final_refine"])   # (same start, one camera each)
    d_pt = (RL @ model["dock_point"] + tL) - (RR @ model["dock_point"] + tR)
    d_n = float(np.degrees(np.arccos(np.clip((RL @ model["dock_normal"]) @ (RR @ model["dock_normal"]), -1, 1))))
    split = dict(dock_point_diff_mm=d_pt.round(3).tolist(), dock_point_diff_norm_mm=float(np.linalg.norm(d_pt)),
                 dock_normal_diff_deg=d_n, rotation_diff_deg=pl.rot_angle_deg(RL @ RR.T),
                 centre_diff_mm=(tL - tR).round(3).tolist())
    T["uncertainty"] = time.time() - t0
    D.update(C=C, cov_info=cinfo, C_dock=Cp, C_normal=Cn, sigma_normal_deg=sig_n, C_centre=Cc,
             split=split, RL=RL, tL=tL, RR=RR, tR=tR)
    say(f"8    formal 1-sigma: docking point ({np.sqrt(Cp[0, 0]):.2f}, {np.sqrt(Cp[1, 1]):.2f}, {np.sqrt(Cp[2, 2]):.2f}) mm, "
        f"normal {sig_n[0]:.2f} deg ({cinfo['n_blocks']} blocks); left-only vs right-only fit: docking point "
        f"{np.linalg.norm(d_pt):.2f} mm, normal {d_n:.2f} deg apart")

    # 9 docking interface in the left IR frame
    Td, dock = pl.docking_frame(R, t, model)
    dp, dn = Td[:3, 3], Td[:3, 2]
    D.update(T_dock=Td, dock=dock)
    say(f"9    docking point ({dp[0]:.1f}, {dp[1]:.1f}, {dp[2]:.1f}) mm, normal ({dn[0]:.3f}, {dn[1]:.3f}, {dn[2]:.3f}), "
        f"{'faces the camera' if dock['facing_cos'] > 0 else 'turned away'} (cos {dock['facing_cos']:.2f})")
    say(f"     range {dock['range_mm']:.1f} mm, bearing az {dock['bearing_deg'][0]:.1f} / el {dock['bearing_deg'][1]:.1f} deg, "
        f"approach angle {dock['approach_angle_deg']:.1f} deg, lateral offset {dock['lateral_offset_mm']:.1f} mm, "
        f"roll/pitch/yaw ({dock['roll_pitch_yaw_deg'][0]:.1f}, {dock['roll_pitch_yaw_deg'][1]:.1f}, {dock['roll_pitch_yaw_deg'][2]:.1f}) deg")
    say(f"     satellite centre ({t[0]:.1f}, {t[1]:.1f}, {t[2]:.1f}) mm")

    lines = [f"{st['matched']}/{st['corners']} matches, {len(idx)} on satellite, {len(normals)} plates",
             f"faces: {', '.join(best['names'])}  (best/2nd {ratio:.2f})",
             f"edges {np.median(np.abs(r_edge)):.2f} px median, stereo points {rms_surf:.2f} mm rms to CAD",
             f"dock ({dp[0]:.0f}, {dp[1]:.0f}, {dp[2]:.0f}) mm  n ({dn[0]:.2f}, {dn[1]:.2f}, {dn[2]:.2f})  range {dock['range_mm']:.0f} mm",
             "green: CAD edges, red: docking normal, yellow/cyan: docking x/y"]
    cv2.imwrite(stem + "_pose.png", draw_overlay(L, Rimg, m, lab2, R, t, model, cam, lines))
    out = dict(
        left=os.path.basename(left_path), right=os.path.basename(right_path), camera=cam["source"],
        model="models/DTU_CubeSat.STL", version=2,
        # pose of the body: X_cam = R x_model + t  (left IR camera frame, mm)
        R_model_to_cam=R.round(7).tolist(), t_mm=t.round(3).tolist(),
        # docking interface
        T_cam_dock=Td.round(6).tolist(),
        dock_point_mm=dp.round(3).tolist(), dock_normal=dn.round(6).tolist(),
        dock_x_axis=Td[:3, 0].round(6).tolist(), dock_y_axis=Td[:3, 1].round(6).tolist(),
        dock_facing_cos=dock["facing_cos"], docking=dock,
        uncertainty=dict(
            note="formal = cluster-robust covariance of the fit (statistical precision only); split_left_right = "
                 "difference between a left-only and a right-only fit (includes systematic effects)",
            dock_point_sigma_mm=np.sqrt(np.diag(Cp)).round(4).tolist(),
            dock_point_cov_mm2=Cp.round(6).tolist(),
            dock_normal_sigma_deg=[round(sig_n[0], 4), round(sig_n[1], 4)],
            centre_sigma_mm=np.sqrt(np.diag(Cc)).round(4).tolist(),
            rotation_sigma_deg=np.degrees(np.sqrt(np.diag(C)[:3])).round(4).tolist(),
            pose_cov_6x6=C.tolist(), n_blocks=cinfo["n_blocks"],
            split_left_right=split),
        plates_seen=best["names"], plate_angles_deg=angles, plate_rms_mm_step4=plane_rms,
        best_over_second=ratio,
        hypotheses=[dict(faces=c["names"], precision=c["precision"], recall=c["recall"], in_box=c["in_box"],
                         score=c["score"], first_rank=c["rank_first"] + 1) for c in cands],
        fit=dict(iterations=len(hist), converged=bool(est["converged"]),
                 n_edge=est["n_edge"], n_edge_left=est["n_edge_left"], n_edge_right=est["n_edge_right"],
                 edge_median_abs_px=float(np.median(np.abs(r_edge))), edge_median_abs_px_left=med_l,
                 edge_median_abs_px_right=med_r, edge_sigma_px=est["sigma_edge_px"],
                 n_stereo_points=int(len(r_surf)), surface_rms_mm=rms_surf, surface_sigma_mm=pl.mad_sigma(r_surf),
                 moved_from_plate_pose_mm=float(np.linalg.norm(t - best["t0"])),
                 moved_from_plate_pose_deg=pl.rot_angle_deg(R @ best["R0"].T)),
        match_stats=st, n_points=int(len(idx)),
        timing_s={k: round(v, 2) for k, v in T.items()})
    D.update(result=out, timing=T)
    json.dump(out, open(stem + "_pose.json", "w"), indent=2)
    say(f"     saved {os.path.basename(stem)}_pose.png / _pose.json  ({', '.join(f'{k} {v:.1f} s' for k, v in T.items())})")
    if plots:
        import cubesat_plots as cplt
        t0 = time.time()
        files = cplt.all_figures(D, model, os.path.join(FIGURES, name))
        say(f"     {len(files)} figures in figures/{name}/  ({time.time() - t0:.1f} s)")
    return out, D


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--left")
    ap.add_argument("--right")
    ap.add_argument("--no-plots", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    model = cm.build_model()
    pl.build_voxels(model)
    print(f"model: {os.path.basename(cm.STL_PATH)}, {len(model['edge_pts'])} edge samples, "
          f"{len(model['surface'])} surface samples ({time.time() - t0:.1f} s)")
    if a.left:
        rp = a.right or right_of(a.left)
        if not rp:
            raise SystemExit(f"cannot guess the right image for {a.left}, use --right")
        pairs = [(a.left, rp)]
    else:
        pairs = all_pairs()
    print(f"{len(pairs)} pair(s): {', '.join(os.path.basename(lp) for lp, _ in pairs)}")
    for lp, rp in pairs:
        run(lp, rp, model, plots=PLOTS and not a.no_plots)
    print(f"\ndone in {time.time() - t0:.0f} s. Next: cubesat_evaluate.py (comparison over all pairs, summary figures).")


if __name__ == "__main__":
    main()
