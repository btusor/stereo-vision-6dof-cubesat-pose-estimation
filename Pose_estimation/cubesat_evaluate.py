"""
Evaluation over ALL pairs in captures/ - run it after cubesat_pose.py (VS Code play button, no arguments).

There is no ground truth for these five pairs, so the pose is judged by four independent tests:

 1. Static-scene consistency. Camera and table do not move and the satellite always stands on the same
    face, so there is ONE table normal n (camera frame) and ONE body direction m (model frame) with
    R_i m = n for every pair i. The residual angle of each pair is a measure of the orientation error
    that needs no reference; the spread of the height of the centre along n is the same for the translation.
 2. Version 1 vs version 2 (v1/ keeps the first version's results): size of the change, orientation margin.
 3. Convergence basin: start the refinement from poses that are wrong by 2/5/10 mm and 1/3/6 deg;
    how often and how precisely does it come back to the same answer?
 4. Calibration error budget: re-run the fit with the camera intrinsics / baseline / disparity changed by
    the amounts that the unverified calibration could be off (cy of the 800-row mode, focal length,
    baseline, rectification) - how far does the docking vector move?

Outputs in figures/summary/: summary.json, table_results.tex, table_quality.tex (booktabs, for the report),
E1_v1_vs_v2, E2_docking_vectors, E3_convergence_basin, E4_error_budget (.png + .pdf).
Option: --quick uses 3 samples per perturbation level instead of 8 (about 3x faster).
"""
import argparse
import json
import os
import time

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import cubesat_model as cm
import cubesat_pose as cp
import cubesat_pose_lib as pl
import cubesat_plots as cplt
from cubesat_plots import BLUE, ORANGE, AQUA, YELLOW, MAGENTA, INK2, MUTED, GRID, AXIS, _title, _save

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "figures", "summary")
V1 = os.path.join(HERE, "v1", "results")
PAIR_COL = [BLUE, ORANGE, AQUA, YELLOW, MAGENTA, "#6250d6", "#e34948", "#008300"]


def table_consistency(Rs, ts):
    """Static-scene test, see module docstring. Returns residual angles (deg), centre heights (mm),
    table normal n (camera frame), body direction m (model frame)."""
    m = np.array([0.0, 1.0, 0.0])
    for _ in range(100):
        n = np.mean([R @ m for R in Rs], axis=0)
        n /= np.linalg.norm(n)
        m = np.mean([R.T @ n for R in Rs], axis=0)
        m /= np.linalg.norm(m)
    ang = np.array([np.degrees(np.arccos(np.clip((R @ m) @ n, -1, 1))) for R in Rs])
    return ang, np.array([n @ t for t in ts]), n, m


def v1_result(name):
    f = os.path.join(V1, f"left_{name}_pose.json")
    if not os.path.isfile(f):
        return None
    j = json.load(open(f))
    return dict(R=np.array(j["R_model_to_cam"]), t=np.array(j["t_mm"]), margin=j.get("best_over_second", np.nan))


def basin_test(D, model, n_per_level, rng, levels=((2.0, 1.0), (5.0, 3.0), (10.0, 6.0), (15.0, 9.0))):
    """Perturb the converged pose, refine again with the full pipeline settings, compare with the solution."""
    cam, grads, Pc = D["cam"], D["grads"], D["Pc"]
    R0, t0 = D["R"], D["t"]
    dp0, dn0 = R0 @ model["dock_point"] + t0, R0 @ model["dock_normal"]
    out = []
    for lv, (st, sr) in enumerate(levels):
        for _ in range(n_per_level):
            Rp = pl.expm_so3(np.radians(sr) * rng.normal(size=3)) @ R0
            tp = t0 + st * rng.normal(size=3)
            R, t, _ = pl.refine_pose_pyramid(Rp, tp, model, cam, D["pyr"], P=Pc, stages=cp.CFG["pyramid"])
            R, t, est = pl.refine_pose(R, t, model, cam, grads, P=Pc, **cp.CFG["final_refine"])
            dd = float(np.linalg.norm(R @ model["dock_point"] + t - dp0))
            dn = float(np.degrees(np.arccos(np.clip((R @ model["dock_normal"]) @ dn0, -1, 1))))
            out.append(dict(level=lv, start_mm=float(np.linalg.norm(tp - t0)), start_deg=pl.rot_angle_deg(Rp @ R0.T),
                            dock_mm=dd, normal_deg=dn))
    return out


CAL_VARIANTS = [
    ("cy +2 px", dict(cy=+2.0)), ("cy -2 px", dict(cy=-2.0)),
    ("cx +2 px", dict(cx=+2.0)), ("cx -2 px", dict(cx=-2.0)),
    ("focal length +1 %", dict(f=+0.01)), ("focal length -1 %", dict(f=-0.01)),
    ("baseline +0.5 mm", dict(B=+0.5)), ("baseline -0.5 mm", dict(B=-0.5)),
    ("disparity +0.25 px", dict(d=+0.25)), ("disparity -0.25 px", dict(d=-0.25)),
]


def calibration_test(D, model):
    """Change the camera model, triangulate again, refine from the solution, report the shift of the docking
    point (mm) and normal (deg) and of the body rotation (deg)."""
    cam, grads = D["cam"], D["grads"]
    R0, t0 = D["R"], D["t"]
    dp0, dn0 = R0 @ model["dock_point"] + t0, R0 @ model["dock_normal"]
    m = D["m"][D["cand"]].copy()
    rows = []
    for name, v in CAL_VARIANTS:
        c2 = dict(cam)
        c2["cy"] += v.get("cy", 0.0)
        c2["cx"] += v.get("cx", 0.0)
        c2["fx"] *= 1 + v.get("f", 0.0)
        c2["fy"] *= 1 + v.get("f", 0.0)
        c2["baseline"] += v.get("B", 0.0)
        m2 = m.copy()
        m2[:, 2] += v.get("d", 0.0)
        P2 = pl.triangulate(m2, c2)
        R, t, _ = pl.refine_pose(R0, t0, model, c2, grads, P=P2, schedule=(4, 3, 2), max_iter=30)
        dp = R @ model["dock_point"] + t
        rows.append(dict(name=name, dock_mm=float(np.linalg.norm(dp - dp0)), dock_dz=float(dp[2] - dp0[2]),
                         normal_deg=float(np.degrees(np.arccos(np.clip((R @ model["dock_normal"]) @ dn0, -1, 1)))),
                         rot_deg=pl.rot_angle_deg(R @ R0.T)))
    return rows


# ---------------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    t_all = time.time()
    model = cm.build_model()
    pl.build_voxels(model)
    runs = []
    for lp, rp in cp.all_pairs():
        out, D = cp.run(lp, rp, model, plots=False, verbose=False)
        if D is not None:
            runs.append(D)
            print(f"pair {D['name']}: {_short(D)}")
    names = [D["name"] for D in runs]
    N = len(runs)
    os.makedirs(OUT, exist_ok=True)
    summary = dict(pairs=names)

    # 1 static-scene consistency, 2 v1 vs v2
    Rs2, ts2 = [D["R"] for D in runs], [D["t"] for D in runs]
    ang2, h2, n2, m2 = table_consistency(Rs2, ts2)
    v1 = [v1_result(n) for n in names]
    have_v1 = all(v is not None for v in v1)
    if have_v1:
        ang1, h1, _, _ = table_consistency([v["R"] for v in v1], [v["t"] for v in v1])
    print("\n1. static-scene consistency (one table normal, one body direction)")
    print(f"   v2 residual angle per pair {np.round(ang2, 2)} deg, rms {np.sqrt(np.mean(ang2 ** 2)):.3f} deg; "
          f"centre height spread {h2.std():.2f} mm; body lean {np.degrees(np.arccos(m2[1])):.2f} deg")
    summary["static_scene_v2"] = dict(residual_deg=ang2.round(4).tolist(), rms_deg=float(np.sqrt(np.mean(ang2 ** 2))),
                                      height_std_mm=float(h2.std()), body_lean_deg=float(np.degrees(np.arccos(m2[1]))))
    if have_v1:
        print(f"   v1 residual angle per pair {np.round(ang1, 2)} deg, rms {np.sqrt(np.mean(ang1 ** 2)):.3f} deg; "
              f"centre height spread {h1.std():.2f} mm")
        dd = [dict(rot=pl.rot_angle_deg(D["R"] @ v["R"].T), centre=float(np.linalg.norm(D["t"] - v["t"])),
                   dock=float(np.linalg.norm((D["R"] @ model["dock_point"] + D["t"]) - (v["R"] @ model["dock_point"] + v["t"]))),
                   normal=float(np.degrees(np.arccos(np.clip((D["R"] @ model["dock_normal"]) @ (v["R"] @ model["dock_normal"]), -1, 1)))))
              for D, v in zip(runs, v1)]
        print("2. v1 -> v2 change per pair: rotation", [round(d["rot"], 2) for d in dd], "deg, docking point",
              [round(d["dock"], 2) for d in dd], "mm, normal", [round(d["normal"], 2) for d in dd], "deg")
        print(f"   orientation margin v1 {np.round([v['margin'] for v in v1], 2)}  v2 {np.round([D['margin'] for D in runs], 2)}")
        summary["static_scene_v1"] = dict(residual_deg=ang1.round(4).tolist(), rms_deg=float(np.sqrt(np.mean(ang1 ** 2))), height_std_mm=float(h1.std()))
        summary["v1_to_v2"] = dd
        summary["margin"] = dict(v1=[float(v["margin"]) for v in v1], v2=[float(D["margin"]) for D in runs])

    # 3 convergence basin
    rng = np.random.default_rng(1)
    nps = 3 if a.quick else 8
    t0 = time.time()
    basin = [basin_test(D, model, nps, rng) for D in runs]
    lv_ok = []
    for lv in range(4):
        rr = [b for bb in basin for b in bb if b["level"] == lv]
        ok = np.mean([(b["dock_mm"] < 0.5 and b["normal_deg"] < 0.3) for b in rr])
        lv_ok.append(float(ok))
    print(f"3. convergence basin ({N * 4 * nps} runs, {time.time() - t0:.0f} s): success rate (docking point < 0.5 mm and normal < 0.3 deg) "
          f"at 2 mm/1 deg: {lv_ok[0]:.0%}, 5 mm/3 deg: {lv_ok[1]:.0%}, 10 mm/6 deg: {lv_ok[2]:.0%}, 15 mm/9 deg: {lv_ok[3]:.0%}")
    summary["basin"] = dict(success_rate=lv_ok, runs=basin)

    # 4 calibration error budget
    t0 = time.time()
    cal = [calibration_test(D, model) for D in runs]
    print(f"4. calibration error budget ({time.time() - t0:.0f} s): mean shift of the docking point / normal")
    for k, (name, _) in enumerate(CAL_VARIANTS):
        print(f"   {name:22s} {np.mean([c[k]['dock_mm'] for c in cal]):5.2f} mm (Z {np.mean([c[k]['dock_dz'] for c in cal]):+5.2f})  "
              f"{np.mean([c[k]['normal_deg'] for c in cal]):5.2f} deg")
    summary["calibration"] = [[c for c in cc] for cc in cal]

    # tables
    write_tables(runs, model, os.path.join(OUT))
    # figures
    files = []
    files += _save(fig_v1_v2(runs, v1 if have_v1 else None, ang1 if have_v1 else None, ang2), OUT, "E1_v1_vs_v2")
    files += _save(fig_vectors(runs, model), OUT, "E2_docking_vectors")
    files += _save(fig_basin(basin, names, lv_ok), OUT, "E3_convergence_basin")
    files += _save(fig_budget(cal, runs), OUT, "E4_error_budget")
    json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
    print(f"\n{len(files)} files in figures/summary/, total {time.time() - t_all:.0f} s")


def _short(D):
    d = D["dock"]
    return (f"docking point ({D['T_dock'][0, 3]:.1f}, {D['T_dock'][1, 3]:.1f}, {D['T_dock'][2, 3]:.1f}) mm, range {d['range_mm']:.0f} mm, "
            f"approach {d['approach_angle_deg']:.0f} deg, margin {D['margin']:.2f}")


def write_tables(runs, model, folder):
    """LaTeX (booktabs) tables for the report + the same as a printed overview."""
    f1 = ["\\begin{tabular}{lrrrrrr}", "\\toprule",
          "pair & $p_x$ [mm] & $p_y$ [mm] & $p_z$ [mm] & $n_x$ & $n_y$ & $n_z$ \\\\", "\\midrule"]
    f2 = ["\\begin{tabular}{lrrrrrrr}", "\\toprule",
          "pair & edge samples & edge median [px] & CAD--stereo rms [mm] & margin & $\\sigma_p$ [mm] & $\\sigma_n$ [deg] & L/R split [mm / deg] \\\\", "\\midrule"]
    for D in runs:
        T = D["T_dock"]
        p, n = T[:3, 3], T[:3, 2]
        r = D["result"]
        f1.append(f"{D['name']} & {p[0]:.1f} & {p[1]:.1f} & {p[2]:.1f} & {n[0]:.3f} & {n[1]:.3f} & {n[2]:.3f} \\\\")
        sd = np.sqrt(np.diag(D["C_dock"]))
        f2.append(f"{D['name']} & {r['fit']['n_edge']} & {r['fit']['edge_median_abs_px']:.2f} & {r['fit']['surface_rms_mm']:.2f} & "
                  f"{D['margin']:.2f} & {np.linalg.norm(sd):.2f} & {D['sigma_normal_deg'][0]:.2f} & "
                  f"{D['split']['dock_point_diff_norm_mm']:.2f} / {D['split']['dock_normal_diff_deg']:.2f} \\\\")
    for f, name in ((f1, "table_results.tex"), (f2, "table_quality.tex")):
        f += ["\\bottomrule", "\\end{tabular}"]
        open(os.path.join(folder, name), "w").write("\n".join(f) + "\n")
    print("\ndocking vector per pair (left IR camera frame, mm):")
    print("pair      docking point (x, y, z)         normal (x, y, z)         range  approach  facing")
    for D in runs:
        T, k = D["T_dock"], D["dock"]
        print(f"{D['name']:6s} ({T[0, 3]:7.1f}, {T[1, 3]:6.1f}, {T[2, 3]:6.1f})  ({T[0, 2]:6.3f}, {T[1, 2]:6.3f}, {T[2, 2]:6.3f})  "
              f"{k['range_mm']:6.1f}  {k['approach_angle_deg']:6.1f}   {k['facing_cos']:5.2f}")


# ---------------------------------------------------------------------------------------------
def fig_v1_v2(runs, v1, ang1, ang2):
    names = [D["name"] for D in runs]
    x = np.arange(len(names))
    fig, axs = plt.subplots(1, 3, figsize=(cplt.W, 2.9), gridspec_kw=dict(wspace=0.45))
    w = 0.38
    ax = axs[0]
    if v1 is not None:
        ax.bar(x - w / 2, [v["margin"] for v in v1], w, color=MUTED, label="version 1")
    ax.bar(x + w / 2 if v1 is not None else x, [D["margin"] for D in runs], w, color=BLUE, label="version 2")
    ax.axhline(1.0, color=INK2, lw=0.8)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("best / second hypothesis")
    ax.set_ylim(0.9, None)
    ax.legend(loc="upper left", fontsize=6.5)
    _title(ax, "(a) orientation margin")
    ax = axs[1]
    if ang1 is not None:
        ax.bar(x - w / 2, ang1, w, color=MUTED, label=f"version 1 (rms {np.sqrt(np.mean(ang1 ** 2)):.2f}°)")
    ax.bar(x + w / 2 if ang1 is not None else x, ang2, w, color=BLUE, label=f"version 2 (rms {np.sqrt(np.mean(ang2 ** 2)):.2f}°)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("deg")
    ax.legend(loc="upper left", fontsize=6.5)
    _title(ax, "(b) static-scene orientation residual")
    ax = axs[2]
    if v1 is not None:
        mdl = cm.build_model()
        dp = [np.linalg.norm((D["R"] @ mdl["dock_point"] + D["t"]) - (v["R"] @ mdl["dock_point"] + v["t"])) for D, v in zip(runs, v1)]
        dn = [np.degrees(np.arccos(np.clip((D["R"] @ mdl["dock_normal"]) @ (v["R"] @ mdl["dock_normal"]), -1, 1))) for D, v in zip(runs, v1)]
        ax.bar(x - w / 2, dp, w, color=BLUE, label="docking point [mm]")
        ax.bar(x + w / 2, dn, w, color=ORANGE, label="docking normal [deg]")
        ax.legend(loc="upper left", fontsize=6.5)
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    _title(ax, "(c) change from v1 to v2")
    fig.suptitle("Version 1 vs version 2 on the five pairs (no ground truth: consistency measures)", x=0.01, ha="left", fontsize=8.5, y=1.02)
    return fig


def fig_vectors(runs, model):
    fig = plt.figure(figsize=(cplt.W, 3.6))
    gs = fig.add_gridspec(1, 3, width_ratios=[1.7, 0.8, 0.8], wspace=0.45)
    ax = fig.add_subplot(gs[0])
    for i, D in enumerate(runs):
        col = PAIR_COL[i % len(PAIR_COL)]
        cplt._box_top_view(ax, D["R"], D["t"], model, color=col, lw=0.8, dock_color=col)
        T = D["T_dock"]
        p, n = T[:3, 3], T[:3, 2]
        ax.annotate("", xy=(p[0] + 50 * n[0], p[2] + 50 * n[2]), xytext=(p[0], p[2]), arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6))
        ax.plot(p[0], p[2], "o", color=col, ms=3.5)
        ax.text(p[0] + 60 * n[0], p[2] + 60 * n[2], D["name"], color=INK2, fontsize=7, ha="center", va="center",
                bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.8))
    ax.plot([0, runs[0]["cam"]["baseline"]], [0, 0], "^", color="black", ms=6)
    ax.set_aspect("equal")
    ax.set_xlabel("X [mm]")
    ax.set_ylabel("Z [mm]")
    ax.set_xlim(-40, 220)
    ax.set_ylim(-20, 340)
    _title(ax, "(a) top view: boxes, docking faces (shaded), docking normals (50 mm)")
    ax = fig.add_subplot(gs[1])
    y = np.arange(len(runs))[::-1]
    ax.barh(y, [D["dock"]["approach_angle_deg"] for D in runs], color=[PAIR_COL[i % 8] for i in range(len(runs))], height=0.6)
    ax.axvline(90, color=INK2, lw=0.8)
    ax.set_yticks(y)
    ax.set_yticklabels([D["name"] for D in runs])
    ax.set_xlabel("deg")
    ax.set_xlim(0, 180)
    ax.grid(False)
    ax.grid(axis="x")
    _title(ax, "(b) approach angle\n(>90: turned away)")
    ax = fig.add_subplot(gs[2])
    ax.barh(y, [D["dock"]["range_mm"] for D in runs], color=[PAIR_COL[i % 8] for i in range(len(runs))], height=0.6)
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlabel("mm")
    ax.grid(False)
    ax.grid(axis="x")
    _title(ax, "(c) range to the\ndocking point")
    fig.suptitle("Docking vectors of all pairs in the left IR camera frame", x=0.01, ha="left", fontsize=8.5, y=1.0)
    return fig


def fig_basin(basin, names, lv_ok):
    fig, axs = plt.subplots(1, 2, figsize=(cplt.W, 3.0), gridspec_kw=dict(wspace=0.3))
    rng = np.random.default_rng(0)
    lab = ["2 mm / 1°", "5 mm / 3°", "10 mm / 6°", "15 mm / 9°"]
    for ax, key, unit, thr in ((axs[0], "dock_mm", "docking point error after refinement [mm]", 0.5), (axs[1], "normal_deg", "docking normal error after refinement [deg]", 0.3)):
        for i, bb in enumerate(basin):
            x = np.array([b["level"] for b in bb]) + (i - len(basin) / 2 + 0.5) * 0.1 + rng.normal(0, 0.012, len(bb))
            ax.plot(x, np.maximum([b[key] for b in bb], 1e-3), "o", ms=3, color=PAIR_COL[i % 8], label=names[i], mec="white", mew=0.3)
        ax.axhline(thr, color=INK2, lw=0.8)
        ax.text(3.45, thr * 1.1, f"success < {thr}", ha="right", fontsize=6.5, color=INK2)
        ax.set_yscale("log")
        ax.set_xticks([0, 1, 2, 3])
        ax.set_xticklabels([f"{l}\n{ok:.0%} ok" for l, ok in zip(lab, lv_ok)])
        ax.set_xlim(-0.5, 3.5)
        ax.set_xlabel("start error (translation / rotation)")
        ax.set_ylabel(unit)
    axs[0].legend(ncol=5, fontsize=6, loc="lower center", bbox_to_anchor=(1.1, -0.4), columnspacing=1.0, handletextpad=0.2)
    _title(axs[0], "(a) docking point")
    _title(axs[1], "(b) docking normal")
    fig.suptitle("Convergence basin of the edge + stereo-point refinement (random start errors around the solution)", x=0.01, ha="left", fontsize=8.5, y=1.02)
    return fig


def fig_budget(cal, runs):
    names = [c["name"] for c in cal[0]]
    fig, axs = plt.subplots(1, 2, figsize=(cplt.W, 3.2), gridspec_kw=dict(wspace=0.25))
    y = np.arange(len(names))[::-1]
    for ax, key, unit, ref in ((axs[0], "dock_mm", "shift of the docking point [mm]", [float(np.linalg.norm(np.sqrt(np.diag(D["C_dock"])))) for D in runs]),
                               (axs[1], "normal_deg", "shift of the docking normal [deg]", [float(D["sigma_normal_deg"][0]) for D in runs])):
        vals = np.array([[c[k][key] for c in cal] for k in range(len(names))])
        ax.barh(y, vals.mean(1), color=BLUE, height=0.6)
        for i in range(vals.shape[1]):
            ax.plot(vals[:, i], y, "o", ms=2.5, color=ORANGE if False else INK2, lw=0)
        ax.axvline(np.mean(ref), color=ORANGE, lw=1.2)
        ax.text(np.mean(ref), y[0] + 0.7, "formal 1σ", color=ORANGE, fontsize=6.5, ha="left", va="bottom")
        ax.set_yticks(y)
        ax.set_yticklabels(names if ax is axs[0] else [])
        ax.set_xlabel(unit)
        ax.grid(False)
        ax.grid(axis="x")
    _title(axs[0], "(a) docking point")
    _title(axs[1], "(b) docking normal")
    fig.suptitle("Calibration error budget: mean over the pairs (bars), every pair (dots)", x=0.01, ha="left", fontsize=8.5, y=1.0)
    return fig


if __name__ == "__main__":
    main()
