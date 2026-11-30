
"""Intrinsic calibration of the RealSense D455 cameras with a checkerboard,
compared against the factory calibration stored in the camera.

Calibrates the LEFT and RIGHT IR cameras (emitter OFF) and optionally the RGB camera,
all at 1280x720. With the two IR cameras it also estimates the stereo baseline.

1. Print a checkerboard (e.g. https://markhedleyjones.com/projects/calibration-checkerboard-collection)
   and glue it to something flat. Measure one square with a ruler / caliper.
2. Set BOARD (number of INNER corners) and SQUARE_MM below.
3. Run with the VS Code play button (or: python realsense_checkerboard_calib.py)
   - Live view: IR left | IR right (| RGB). Corners are drawn where detected,
     green dots show the corners already captured (aim to cover the whole image).
   - SPACE  capture the current view (stored for every camera that sees the board)
            take 15-25 views: different angles (tilt up to ~45 deg), distances,
            and positions, including near the image corners
   - c      calibrate, compare with factory values, save, quit
   - a      toggle IR auto exposure,  + / -  IR exposure,  g / h  IR gain
   - e      toggle IR emitter (keep it OFF: the dot pattern disturbs corner detection)
   - q/Esc  quit without calibrating

Outputs (folder calib_output/ next to this script):
   realsense_calib_<stamp>.npz   K, dist, rms per camera + stereo R, T
   realsense_calib_<stamp>.json  same, human readable, with factory values side by side
   calib_images_<stamp>/         the raw captured frames, so the calibration can be
                                 re-run offline:  --images calib_output/calib_images_<stamp>

Note: the 1280x720 Y8 IR images come out of the camera already rectified, the factory
model for them is therefore zero distortion and the same K for left and right. Expect
your fitted distortion to come out close to zero too; a large k1 means bad views.
"""
import argparse
import glob
import json
import os
import time

import cv2
import numpy as np

# ---------------------------------------------------------------- settings
WIDTH, HEIGHT, FPS = 1280, 720, 30
BOARD = (8, 6)              # inner corners (columns, rows)
SQUARE_MM = 30            # measured square size in mm
CALIBRATE_COLOR = True      # also calibrate the RGB camera
MIN_VIEWS = 10
PREVIEW_SCALE = 0.5         # live board detection on a downscaled image (speed); capture uses full res

HERE = os.path.dirname(os.path.abspath(__file__))
OUT_DIR = os.path.join(HERE, "calib_output")
CAMS = ["ir_left", "ir_right", "color"]

# 3D corner coordinates in the board frame (z = 0), mm
OBJP = np.zeros((BOARD[0] * BOARD[1], 3), np.float32)
OBJP[:, :2] = np.mgrid[0:BOARD[0], 0:BOARD[1]].T.reshape(-1, 2) * SQUARE_MM
CRITERIA = (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.001)
FIND_FLAGS = cv2.CALIB_CB_ADAPTIVE_THRESH | cv2.CALIB_CB_NORMALIZE_IMAGE | cv2.CALIB_CB_FAST_CHECK


# ---------------------------------------------------------------- helpers
def find_corners(gray, refine=True):
    found, corners = cv2.findChessboardCorners(gray, BOARD, FIND_FLAGS)
    if found and refine:
        corners = cv2.cornerSubPix(gray, corners, (11, 11), (-1, -1), CRITERIA)
    return found, corners


def find_corners_preview(gray):
    """Fast detection for the live view: half-size image, no sub-pixel refinement."""
    small = cv2.resize(gray, None, fx=PREVIEW_SCALE, fy=PREVIEW_SCALE, interpolation=cv2.INTER_AREA)
    found, corners = cv2.findChessboardCorners(small, BOARD, FIND_FLAGS)
    return found, (corners / PREVIEW_SCALE if found else None)


def intr_to_dict(i):
    K = [[i.fx, 0.0, i.ppx], [0.0, i.fy, i.ppy], [0.0, 0.0, 1.0]]
    return {"width": i.width, "height": i.height, "fx": i.fx, "fy": i.fy, "cx": i.ppx, "cy": i.ppy,
            "K": K, "model": str(i.model), "coeffs": list(i.coeffs)}


def factory_dist(f):
    """librealsense Brown-Conrady coeffs are (k1 k2 p1 p2 k3), same order as OpenCV.
    The colour camera uses 'inverse Brown-Conrady' (undistort direction), so its
    coefficients are not directly comparable with OpenCV's; we still list them."""
    return np.array(f["coeffs"][:5], dtype=np.float64)


def rms_with_fixed_K(obj_list, img_list, K, dist):
    """Reprojection RMS when K/dist are kept fixed and only the board pose is fitted per view.
    Same views, same metric as calibrateCamera's RMS -> fair comparison with the factory K."""
    sq, n = 0.0, 0
    for objp, imgp in zip(obj_list, img_list):
        ok, rvec, tvec = cv2.solvePnP(objp, imgp, K, dist, flags=cv2.SOLVEPNP_ITERATIVE)
        if not ok:
            continue
        proj, _ = cv2.projectPoints(objp, rvec, tvec, K, dist)
        sq += np.sum((proj.reshape(-1, 2) - imgp.reshape(-1, 2)) ** 2)
        n += len(objp)
    return float(np.sqrt(sq / n)) if n else float("nan")


def to_bgr(img):
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR) if img.ndim == 2 else img.copy()


# ---------------------------------------------------------------- live capture
def capture(stamp):
    import pyrealsense2 as rs

    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.infrared, 1, WIDTH, HEIGHT, rs.format.y8, FPS)
    config.enable_stream(rs.stream.infrared, 2, WIDTH, HEIGHT, rs.format.y8, FPS)
    if CALIBRATE_COLOR:
        config.enable_stream(rs.stream.color, WIDTH, HEIGHT, rs.format.bgr8, FPS)
    profile = pipeline.start(config)

    device = profile.get_device()
    stereo = device.first_depth_sensor()          # the IR cameras belong to the depth sensor
    emitter_on = False
    if stereo.supports(rs.option.emitter_enabled):
        stereo.set_option(rs.option.emitter_enabled, 0)
    auto_exp = True
    stereo.set_option(rs.option.enable_auto_exposure, 1)

    # factory calibration, read live from the camera
    ir1 = profile.get_stream(rs.stream.infrared, 1).as_video_stream_profile()
    ir2 = profile.get_stream(rs.stream.infrared, 2).as_video_stream_profile()
    ex12 = ir1.get_extrinsics_to(ir2)
    factory = {
        "serial": device.get_info(rs.camera_info.serial_number),
        "firmware": device.get_info(rs.camera_info.firmware_version),
        "ir_left": intr_to_dict(ir1.get_intrinsics()),
        "ir_right": intr_to_dict(ir2.get_intrinsics()),
        # librealsense rotation is column-major -> transpose to get the usual row-major R
        "R_left_to_right": np.array(ex12.rotation).reshape(3, 3).T.tolist(),
        "t_left_to_right_mm": (np.array(ex12.translation) * 1000.0).tolist(),
        "baseline_mm": float(abs(ex12.translation[0]) * 1000.0),
    }
    if CALIBRATE_COLOR:
        col = profile.get_stream(rs.stream.color).as_video_stream_profile()
        factory["color"] = intr_to_dict(col.get_intrinsics())
    print(f"D455 {factory['serial']}  FW {factory['firmware']}  factory baseline "
          f"{factory['baseline_mm']:.2f} mm")
    for c in [c for c in CAMS if c in factory]:
        f = factory[c]
        print(f"  factory {c:8s} fx={f['fx']:.2f} fy={f['fy']:.2f} cx={f['cx']:.2f} cy={f['cy']:.2f} "
              f"coeffs={np.round(f['coeffs'], 4).tolist()}")

    img_dir = os.path.join(OUT_DIR, f"calib_images_{stamp}")
    cams = [c for c in CAMS if c in factory]
    shots = []                                    # list of {cam: image}
    coverage = {c: [] for c in cams}
    win = "D455 calibration  (SPACE capture, c calibrate, a/+/-/g/h exposure, e emitter, q quit)"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    do_calib = False
    det = {c: (False, None) for c in cams}         # last live detection per camera
    frame_i = 0
    try:
        while True:
            frames = pipeline.wait_for_frames()
            imgs = {"ir_left": frames.get_infrared_frame(1), "ir_right": frames.get_infrared_frame(2)}
            if CALIBRATE_COLOR:
                imgs["color"] = frames.get_color_frame()
            if not all(imgs.values()):
                continue
            imgs = {c: np.asanyarray(f.get_data()).copy() for c, f in imgs.items()}

            # live detection: one camera per frame (round robin) on a half-size image,
            # otherwise findChessboardCorners on 3 full-res images makes the view stutter
            c_det = cams[frame_i % len(cams)]
            frame_i += 1
            g = imgs[c_det] if imgs[c_det].ndim == 2 else cv2.cvtColor(imgs[c_det], cv2.COLOR_BGR2GRAY)
            det[c_det] = find_corners_preview(g)
            tiles = []
            for c in cams:
                found, corners = det[c]
                v = to_bgr(imgs[c])
                for p in coverage[c]:
                    cv2.circle(v, p, 3, (0, 200, 0), -1)
                if found:
                    cv2.drawChessboardCorners(v, BOARD, corners, found)
                cv2.putText(v, f"{c}: {'BOARD' if found else 'no board'}", (10, 35),
                            cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 255, 0) if found else (0, 0, 255), 2)
                tiles.append(v)
            view = np.hstack(tiles)
            exp = stereo.get_option(rs.option.exposure)
            gain = stereo.get_option(rs.option.gain)
            txt = (f"captured {len(shots)}   IR exp {exp:.0f} us {'(auto)' if auto_exp else '(manual)'}"
                   f"  gain {gain:.0f}  mean {imgs['ir_left'].mean():.0f}"
                   f"  emitter {'ON' if emitter_on else 'OFF'}")
            cv2.rectangle(view, (0, HEIGHT - 45), (view.shape[1], HEIGHT), (0, 0, 0), -1)
            cv2.putText(view, txt, (10, HEIGHT - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 255), 2)
            cv2.imshow(win, cv2.resize(view, None, fx=0.5, fy=0.5, interpolation=cv2.INTER_AREA))

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key == ord(" "):
                found_any, full = {}, {}
                for c in cams:                    # full-resolution detection only on capture
                    gray = imgs[c] if imgs[c].ndim == 2 else cv2.cvtColor(imgs[c], cv2.COLOR_BGR2GRAY)
                    found_any[c], full[c] = find_corners(gray)
                if not any(found_any.values()):
                    print("No board in any camera, view not captured")
                    continue
                os.makedirs(img_dir, exist_ok=True)
                k = len(shots)
                for c in cams:
                    cv2.imwrite(os.path.join(img_dir, f"{k:03d}_{c}.png"), imgs[c])
                    if found_any[c]:
                        coverage[c] += [tuple(int(v) for v in p) for p in full[c].reshape(-1, 2)]
                shots.append(imgs)
                print(f"Captured view {len(shots)}: " +
                      ", ".join(f"{c} {'ok' if found_any[c] else '-'}" for c in cams))
            elif key == ord("c"):
                n_left = sum(1 for _ in coverage["ir_left"]) // (BOARD[0] * BOARD[1])
                if n_left < MIN_VIEWS:
                    print(f"Capture at least {MIN_VIEWS} views first (ir_left has {n_left})")
                    continue
                do_calib = True
                break
            elif key == ord("a"):
                auto_exp = not auto_exp
                stereo.set_option(rs.option.enable_auto_exposure, 1 if auto_exp else 0)
            elif key in (ord("+"), ord("="), ord("-"), ord("_")):
                if auto_exp:
                    auto_exp = False
                    stereo.set_option(rs.option.enable_auto_exposure, 0)
                r = stereo.get_option_range(rs.option.exposure)
                f = 1.25 if key in (ord("+"), ord("=")) else 0.8
                stereo.set_option(rs.option.exposure, float(np.clip(exp * f, r.min, r.max)))
            elif key in (ord("g"), ord("h")):
                r = stereo.get_option_range(rs.option.gain)
                step = 8 if key == ord("g") else -8
                stereo.set_option(rs.option.gain, float(np.clip(gain + step, r.min, r.max)))
            elif key == ord("e") and stereo.supports(rs.option.emitter_enabled):
                emitter_on = not emitter_on
                stereo.set_option(rs.option.emitter_enabled, 1 if emitter_on else 0)
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()

    if do_calib:
        os.makedirs(img_dir, exist_ok=True)
        with open(os.path.join(img_dir, "factory.json"), "w") as fh:
            json.dump(factory, fh, indent=2)
    return (shots, factory) if do_calib else (None, None)


def load_images(img_dir):
    """Re-load the frames of an earlier run (for offline re-calibration)."""
    with open(os.path.join(img_dir, "factory.json")) as fh:
        factory = json.load(fh)
    shots = {}
    for path in sorted(glob.glob(os.path.join(img_dir, "*_*.png"))):
        name = os.path.splitext(os.path.basename(path))[0]
        k, cam = name.split("_", 1)
        if cam in CAMS:
            img = cv2.imread(path, cv2.IMREAD_UNCHANGED)
            shots.setdefault(int(k), {})[cam] = img
    return [shots[k] for k in sorted(shots)], factory


# ---------------------------------------------------------------- calibration
def calibrate(shots, factory, stamp):
    cams = [c for c in CAMS if c in factory]
    size = (WIDTH, HEIGHT)
    pts = {c: [None] * len(shots) for c in cams}        # per view corners or None
    for i, s in enumerate(shots):
        for c in cams:
            if c not in s:
                continue
            gray = s[c] if s[c].ndim == 2 else cv2.cvtColor(s[c], cv2.COLOR_BGR2GRAY)
            found, corners = find_corners(gray)
            if found:
                pts[c][i] = corners

    result = {"stamp": stamp, "board_inner_corners": BOARD, "square_mm": SQUARE_MM,
              "width": WIDTH, "height": HEIGHT, "factory": factory, "own": {}}
    npz = {}
    print("\n================ intrinsic calibration ================")
    for c in cams:
        img_pts = [p for p in pts[c] if p is not None]
        if len(img_pts) < MIN_VIEWS:
            print(f"{c}: only {len(img_pts)} views with the board, skipped (need {MIN_VIEWS})")
            continue
        obj_pts = [OBJP] * len(img_pts)
        rms, K, dist, _, _ = cv2.calibrateCamera(obj_pts, img_pts, size, None, None)
        f = factory[c]
        Kf, df = np.array(f["K"]), factory_dist(f)
        rms_f = rms_with_fixed_K(obj_pts, img_pts, Kf, df if c != "color" else np.zeros(5))
        rms_o = rms_with_fixed_K(obj_pts, img_pts, K, dist)

        print(f"\n--- {c}  ({len(img_pts)} views) ---")
        print(f"RMS reprojection error: {rms:.3f} px  (good: < 0.5, ok: < 1)")
        print(f"            {'own':>10s} {'factory':>10s} {'diff':>9s}")
        for name, a, b in [("fx", K[0, 0], Kf[0, 0]), ("fy", K[1, 1], Kf[1, 1]),
                           ("cx", K[0, 2], Kf[0, 2]), ("cy", K[1, 2], Kf[1, 2])]:
            print(f"  {name:8s}  {a:10.2f} {b:10.2f} {a - b:+9.2f}")
        print("  dist own     (k1 k2 p1 p2 k3):", np.round(dist.ravel(), 4).tolist())
        print("  dist factory (k1 k2 p1 p2 k3):", np.round(df, 4).tolist(),
              "(inverse Brown-Conrady, not comparable)" if c == "color" else "")
        print(f"  same views, reprojection RMS with OWN K: {rms_o:.3f} px, with FACTORY K: {rms_f:.3f} px"
              + ("  (factory distortion ignored)" if c == "color" else ""))

        result["own"][c] = {"views": len(img_pts), "rms_px": float(rms), "K": K.tolist(),
                            "fx": K[0, 0], "fy": K[1, 1], "cx": K[0, 2], "cy": K[1, 2],
                            "dist_k1k2p1p2k3": dist.ravel().tolist(),
                            "rms_same_views_factory_K_px": rms_f}
        npz[f"K_{c}"], npz[f"dist_{c}"], npz[f"rms_{c}"] = K, dist, rms

    # stereo extrinsics of the IR pair, intrinsics kept fixed at the own values
    if "ir_left" in result["own"] and "ir_right" in result["own"]:
        both = [i for i in range(len(shots)) if pts["ir_left"][i] is not None
                and pts["ir_right"][i] is not None]
        if len(both) >= MIN_VIEWS:
            KL, dL = npz["K_ir_left"], npz["dist_ir_left"]
            KR, dR = npz["K_ir_right"], npz["dist_ir_right"]
            rms, *_, R, T, E, F = cv2.stereoCalibrate(
                [OBJP] * len(both), [pts["ir_left"][i] for i in both],
                [pts["ir_right"][i] for i in both], KL, dL, KR, dR, size,
                flags=cv2.CALIB_FIX_INTRINSIC, criteria=CRITERIA)
            ang = np.degrees(np.linalg.norm(cv2.Rodrigues(R)[0]))
            print(f"\n--- IR stereo (left -> right, {len(both)} views) ---")
            print(f"RMS: {rms:.3f} px")
            print(f"  T own     [mm]: {np.round(T.ravel(), 2).tolist()}  |T| = {np.linalg.norm(T):.2f}")
            print(f"  T factory [mm]: {np.round(factory['t_left_to_right_mm'], 2).tolist()}"
                  f"  baseline = {factory['baseline_mm']:.2f}")
            print(f"  rotation between L and R: {ang:.3f} deg  (factory: R = I for the rectified Y8 pair)")
            result["own"]["stereo"] = {"views": len(both), "rms_px": float(rms), "R": R.tolist(),
                                       "T_mm": T.ravel().tolist(), "baseline_mm": float(np.linalg.norm(T)),
                                       "rotation_deg": float(ang)}
            npz.update(R_stereo=R, T_stereo_mm=T, rms_stereo=rms)
        else:
            print(f"\nStereo: only {len(both)} views with the board in both IR images, skipped")

    os.makedirs(OUT_DIR, exist_ok=True)
    base = os.path.join(OUT_DIR, f"realsense_calib_{stamp}")
    np.savez(base + ".npz", width=WIDTH, height=HEIGHT, square_mm=SQUARE_MM, **npz)
    with open(base + ".json", "w") as fh:
        json.dump(result, fh, indent=2, default=float)
    print(f"\nSaved {base}.npz and .json")


def main():
    ap = argparse.ArgumentParser(description="D455 checkerboard intrinsic calibration vs factory values")
    ap.add_argument("--images", default=None,
                    help="re-calibrate offline from a saved calib_images_<stamp> folder")
    args = ap.parse_args()

    stamp = time.strftime("%Y%m%d_%H%M%S")
    if args.images:
        shots, factory = load_images(args.images)
        print(f"Loaded {len(shots)} views from {args.images}")
    else:
        shots, factory = capture(stamp)
    if shots:
        calibrate(shots, factory, stamp)


if __name__ == "__main__":
    main()
