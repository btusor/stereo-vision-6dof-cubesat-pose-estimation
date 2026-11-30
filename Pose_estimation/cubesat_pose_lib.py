"""Own building blocks for the CubeSat stereo pose pipeline (numpy only).

Part A is taken over UNCHANGED from Test/Rubiks_cube/rubik_pose_lib.py (what worked there stays):
  Shi-Tomasi corners, ZNCC row matching + L/R check, triangulation, DBSCAN from the nearest point,
  sequential RANSAC face planes, LM tools (Rodrigues, nearest rotation, 24 axis rotations).
Part B is new / extended for the CubeSat:
  - box instead of cube: every face has its own plate offset and size (from the STL, cubesat_model.py)
  - orientation: the 24 axis-aligned hypotheses are scored by how well the projected CAD EDGES lie on
    image gradients in BOTH IR images (instead of sticker brightness); plus a size check
  - occlusion: z-buffer of the CAD surface for the hypothesised pose, hidden edges are not used
  - refinement: LM on edge distances (left + right image, px) together with the stereo point-to-plate
    distances (mm) -> sub-pixel model-to-image alignment
No OpenCV in here: cv2 is used only in cubesat_pose.py for image I/O and drawing.
Units: 3D points in mm, left IR camera frame (x right, y down, z forward).
"""
import itertools
import json
import os

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view as swv


# ==============================================================================================
# PART A - from rubik_pose_lib.py (unchanged)
# ==============================================================================================
def load_camera(meta_path, fallback_json=None, height=None):
    """fx, fy, cx, cy (px) and baseline (mm) of the rectified left IR camera.
    Prefers the <stamp>_meta.json written by the capture script, unless its image height differs from
    `height`; falls back to the camera json (fx, cx, cy, baseline_m)."""
    m = json.load(open(meta_path)) if meta_path and os.path.isfile(meta_path) else None
    if m and height and m["ir_left"]["height"] != height:
        print(f"  {os.path.basename(meta_path)} is {m['ir_left']['height']} rows, image has {height}: ignoring it")
        m = None
    if m:
        L = m["ir_left"]
        return dict(fx=L["fx"], fy=L["fy"], cx=L["cx"], cy=L["cy"], baseline=1000.0 * m["baseline_m"],
                    source=os.path.basename(meta_path))
    c = json.load(open(fallback_json))
    return dict(fx=c["fx"], fy=c.get("fy", c["fx"]), cx=c["cx"], cy=c["cy"],
                baseline=1000.0 * c["baseline_m"], source=os.path.basename(fallback_json))


def project(P, cam):
    """3D points (N,3) in the left IR frame -> pixels (N,2). Pinhole, no distortion (IR is rectified)."""
    P = np.atleast_2d(P)
    return np.stack([cam["fx"] * P[:, 0] / P[:, 2] + cam["cx"],
                     cam["fy"] * P[:, 1] / P[:, 2] + cam["cy"]], 1)


def conv1d(img, k, axis):
    """Separable convolution along one axis (edge padding)."""
    r = len(k) // 2
    pad = [(0, 0), (0, 0)]
    pad[axis] = (r, r)
    p = np.pad(img, pad, mode="edge")
    out = np.zeros(img.shape, dtype=np.float64)
    for i, w in enumerate(k):
        sl = [slice(None), slice(None)]
        sl[axis] = slice(i, i + img.shape[axis])
        out += w * p[tuple(sl)]
    return out


def gauss(img, sigma):
    r = int(np.ceil(3 * sigma))
    x = np.arange(-r, r + 1)
    k = np.exp(-x ** 2 / (2 * sigma ** 2))
    k /= k.sum()
    return conv1d(conv1d(img, k, 0), k, 1)


def sobel(img):
    """Sobel = smoothing [1,2,1] in one direction x central difference in the other."""
    s, d = np.array([1, 2, 1]) / 4.0, np.array([1, 0, -1]) / 2.0
    return conv1d(conv1d(img, s, 0), d, 1), conv1d(conv1d(img, s, 1), d, 0)


def shi_tomasi(img, sigma_d=1.0, sigma_i=2.0):
    """Shi-Tomasi score = smaller eigenvalue of the structure tensor (Gaussian window)."""
    gx, gy = sobel(gauss(img.astype(np.float64), sigma_d))
    a, b, c = gauss(gx * gx, sigma_i), gauss(gy * gy, sigma_i), gauss(gx * gy, sigma_i)
    tr = a + b
    disc = np.maximum(tr * tr - 4.0 * (a * b - c * c), 0.0)
    return 0.5 * (tr - np.sqrt(disc))


def pick_corners(score, quality=0.01, min_dist=6, max_n=800, border=12):
    """Local maxima above quality * (99.5th percentile), strongest first, greedy minimum distance,
    then sub-pixel position from a parabola fit in x and y. Returns (N,2) array of (u, v)."""
    p = np.pad(score, 1, mode="constant", constant_values=-np.inf)
    mx = swv(p, (3, 3)).max(axis=(2, 3))
    m = (score == mx) & (score > quality * np.percentile(score, 99.5))
    m[:border] = m[-border:] = False
    m[:, :border] = m[:, -border:] = False
    v, u = np.nonzero(m)
    order = np.argsort(score[v, u])[::-1]
    v, u = v[order], u[order]
    keep = []
    taken = np.zeros(score.shape, bool)
    r = int(np.ceil(min_dist))
    yy, xx = np.mgrid[-r:r + 1, -r:r + 1]
    disk = yy ** 2 + xx ** 2 < min_dist ** 2
    for i in range(len(u)):
        if taken[v[i], u[i]]:
            continue
        keep.append(i)
        taken[v[i] - r:v[i] + r + 1, u[i] - r:u[i] + r + 1] |= disk
        if len(keep) == max_n:
            break
    v, u = v[keep], u[keep]
    S = score
    du = 0.5 * (S[v, u - 1] - S[v, u + 1]) / (S[v, u - 1] - 2 * S[v, u] + S[v, u + 1] - 1e-12)
    dv = 0.5 * (S[v - 1, u] - S[v + 1, u]) / (S[v - 1, u] - 2 * S[v, u] + S[v + 1, u] - 1e-12)
    return np.stack([u + np.clip(du, -0.5, 0.5), v + np.clip(dv, -0.5, 0.5)], 1)


def zncc_row(src, dst, u, v, half, dmin, dmax, direction=+1):
    """ZNCC of the src patch at (u, v) against every dst patch at (u - direction*d, v), d = dmin..dmax."""
    u, v = int(round(u)), int(round(v))
    H, W = dst.shape
    if v - half < 0 or v + half >= H or u - half < 0 or u + half >= W:
        return None
    f = src[v - half:v + half + 1, u - half:u + half + 1]
    f = f - f.mean()
    nf = np.sqrt((f * f).sum())
    if nf < 1e-6:
        return None
    if direction > 0:
        lo, hi = max(u - dmax - half, 0), u - dmin + half + 1
    else:
        lo, hi = u + dmin - half, min(u + dmax + half + 1, W)
    if hi - lo < 2 * half + 3:
        return None
    win = swv(dst[v - half:v + half + 1, lo:hi], (2 * half + 1, 2 * half + 1))[0]
    win = win - win.mean(axis=(1, 2), keepdims=True)
    s = (win * f).sum(axis=(1, 2)) / (np.sqrt((win * win).sum(axis=(1, 2))) * nf + 1e-9)
    x = lo + half + np.arange(len(s))
    d = (u - x) if direction > 0 else (x - u)
    return d.astype(float), s


def best_peak(d, s, excl):
    """Best ZNCC peak with sub-pixel disparity, and the best score further than `excl` px away."""
    i = int(np.argmax(s))
    far = np.abs(d - d[i]) > excl
    second = s[far].max() if far.any() else -1.0
    if i == 0 or i == len(s) - 1:
        return None, s[i], second
    a, b, c = s[i - 1], s[i], s[i + 1]
    den = a - 2 * b + c
    off = 0.5 * (a - c) / den if den < 0 else 0.0
    step = d[i + 1] - d[i]
    return d[i] + off * step, s[i], second


def match_corners(L, R, pts, half=7, dmin=20, dmax=450, min_zncc=0.8, min_unique=0.05,
                  excl=3, lr_tol=1.0):
    """Row search for every left corner with rejection statistics. Returns (N,4) (u, v, d, zncc), stats."""
    L = L.astype(np.float64)
    R = R.astype(np.float64)
    st = dict(corners=len(pts), no_peak=0, low_score=0, ambiguous=0, failed_lr=0, matched=0)
    out = []
    for u, v in pts:
        r = zncc_row(L, R, u, v, half, dmin, dmax, +1)
        if r is None:
            st["no_peak"] += 1
            continue
        disp, best, second = best_peak(*r, excl)
        if disp is None:
            st["no_peak"] += 1
            continue
        if best < min_zncc:
            st["low_score"] += 1
            continue
        if best - second < min_unique:
            st["ambiguous"] += 1
            continue
        back = zncc_row(R, L, u - disp, v, half, dmin, dmax, -1)
        bd = best_peak(*back, excl)[0] if back is not None else None
        if bd is None or abs(bd - disp) > lr_tol:
            st["failed_lr"] += 1
            continue
        out.append((u, v, disp, best))
    st["matched"] = len(out)
    return np.array(out).reshape(-1, 4), st


def triangulate(m, cam):
    """Rectified stereo: Z = f B / d, then back-projection through the left camera. mm."""
    u, v, d = m[:, 0], m[:, 1], m[:, 2]
    Z = cam["fx"] * cam["baseline"] / d
    return np.stack([(u - cam["cx"]) * Z / cam["fx"], (v - cam["cy"]) * Z / cam["fy"], Z], 1)


def dbscan_nearest(P, eps=12.0, min_pts=4, min_size=15, min_width=6.0):
    """DBSCAN visiting points from near to far; mask of the first (nearest) non-collinear cluster."""
    N = len(P)
    D = np.linalg.norm(P[:, None] - P[None], axis=2)
    nb = [np.nonzero(D[i] < eps)[0] for i in range(N)]
    core = np.array([len(n) >= min_pts for n in nb])
    label = -np.ones(N, int)
    c = 0
    for i in np.argsort(P[:, 2]):
        if label[i] >= 0 or not core[i]:
            continue
        label[i] = c
        stack = [i]
        while stack:
            j = stack.pop()
            if not core[j]:
                continue
            for k in nb[j]:
                if label[k] < 0:
                    label[k] = c
                    stack.append(k)
        if (label == c).sum() >= min_size:
            Q = P[label == c]
            sd = np.sqrt(np.linalg.eigvalsh(np.cov((Q - Q.mean(0)).T)))
            if sd[1] >= min_width:
                return label == c
        c += 1
    return np.zeros(N, bool)


def region_around(P, seed, radius):
    """Points closer than `radius` to the centroid of the seed cluster."""
    return np.linalg.norm(P - P[seed].mean(0), axis=1) < radius


def fit_plane_ransac(P, thresh=1.5, iters=1500, rng=None):
    rng = rng or np.random.default_rng(0)
    best = None
    for _ in range(iters):
        a, b, c = P[rng.choice(len(P), 3, replace=False)]
        n = np.cross(b - a, c - a)
        nn = np.linalg.norm(n)
        if nn < 1e-9:
            continue
        n /= nn
        inl = np.abs((P - a) @ n) < thresh
        if best is None or inl.sum() > best.sum():
            best = inl
    Q = P[best]
    c0 = Q.mean(0)
    n = np.linalg.svd(Q - c0)[2][2]
    return n, c0, best


def find_faces(P, max_faces=3, thresh=1.5, min_pts=5, max_cos=0.35, max_extent=95.0):
    """Up to 3 roughly perpendicular, compact RANSAC planes; normals point to the camera."""
    label = -np.ones(len(P), int)
    normals = []
    rest = np.arange(len(P))
    rng = np.random.default_rng(0)
    for _ in range(6):
        if len(normals) == max_faces or len(rest) < min_pts:
            break
        n, c0, inl = fit_plane_ransac(P[rest], thresh, rng=rng)
        if inl.sum() < min_pts:
            break
        Q = P[rest[inl]]
        extent = np.linalg.norm(Q[:, None] - Q[None], axis=2).max()
        if extent < max_extent and all(abs(n @ m) < max_cos for m in normals):
            if n @ c0 > 0:
                n = -n
            label[rest[inl]] = len(normals)
            normals.append(n)
        rest = rest[~inl]
    if len(normals) == 3 and np.linalg.det(np.array(normals).T) < 0:
        normals[1], normals[2] = normals[2], normals[1]
        l1, l2 = label == 1, label == 2
        label[l1], label[l2] = 2, 1
    return np.array(normals), label


def nearest_rotation(M):
    U, _, Vt = np.linalg.svd(M)
    return U @ np.diag([1, 1, np.linalg.det(U @ Vt)]) @ Vt


def skew(w):
    return np.array([[0, -w[2], w[1]], [w[2], 0, -w[0]], [-w[1], w[0], 0]])


def expm_so3(w):
    """Rodrigues: rotation vector -> rotation matrix."""
    th = np.linalg.norm(w)
    if th < 1e-12:
        return np.eye(3) + skew(w)
    K = skew(w / th)
    return np.eye(3) + np.sin(th) * K + (1 - np.cos(th)) * K @ K


def axis_rotations():
    """The 24 rotations that map the coordinate axes onto each other (signed permutations, det +1)."""
    out = []
    for perm in itertools.permutations(range(3)):
        for signs in itertools.product((1, -1), repeat=3):
            G = np.zeros((3, 3))
            for i in range(3):
                G[i, perm[i]] = signs[i]
            if np.linalg.det(G) > 0:
                out.append(G)
    return out


# ==============================================================================================
# PART B - CubeSat (box with known plates + CAD edges)
# ==============================================================================================
def frame_from_normals(normals):
    """Right-handed frame A whose first columns are the measured face normals (2 or 3 faces)."""
    n = list(normals[:3])
    if len(n) == 2:
        n.append(np.cross(n[0], n[1]))
    return nearest_rotation(np.array(n).T)


def face_of(model, m):
    """The model face whose outward normal is the signed axis m."""
    for f in model["faces"]:
        if np.allclose(f["normal"], m):
            return f
    raise ValueError(m)


def hypothesis_pose(P, label, A, G, model, n_faces, cand):
    """Pose for one of the 24 hypotheses. R = A G maps model -> camera; fitted axis i (measured face i)
    is model direction m_i = G^T e_i. Each measured plate gives the translation along its normal:
        a_i . t = a_i . mean(points of face i) - offset(model face m_i)
    For an unseen axis (only 2 faces) the box is slid along that axis to the window (model length)
    holding the most object points - like the Rubik code. Returns R, t, faces (list of model faces)."""
    R = A @ G
    t = np.zeros(3)
    faces = []
    for i in range(3):
        a = A[:, i]
        m = G.T @ np.eye(3)[i]
        f = face_of(model, m)
        if i < n_faces:
            faces.append(f)
            t += a * (a @ P[label == i].mean(0) - f["offset"])
        else:
            h = model["half"][int(np.argmax(np.abs(m)))]
            x = P[cand] @ a
            starts = np.sort(x)
            cnt = np.array([np.sum((x >= s) & (x <= s + 2 * h)) for s in starts])
            s0 = starts[cnt == cnt.max()].mean()
            t += a * (s0 + h)
    return R, t, faces


def refine_planes_lm(P, label, R, t, faces, iters=20, huber=1.0):
    """LM on point-to-plate distances, the Rubik refine_pose_lm with one offset per face:
        r = a_k . (p - t) - offset_k,   a_k = R m_k (outward plate normal in the camera frame)."""
    idx = np.nonzero(label >= 0)[0]
    if len(idx) < 6:
        return R, t, np.zeros(0)
    Q, k = P[idx], label[idx]
    M = np.array([f["normal"] for f in faces])[k]
    off = np.array([f["offset"] for f in faces])[k]
    lam = 1e-3

    def residuals(R, t):
        return np.einsum("ij,ij->i", Q - t, M @ R.T) - off
    r = residuals(R, t)
    for _ in range(iters):
        a = M @ R.T
        J = np.hstack([np.cross(a, Q - t), -a])
        w8 = np.where(np.abs(r) < huber, 1.0, huber / np.abs(r))
        H = J.T @ (J * w8[:, None])
        g = J.T @ (w8 * r)
        while True:
            dx = -np.linalg.solve(H + lam * np.diag(np.diag(H) + 1e-9), g)
            R2, t2 = expm_so3(dx[:3]) @ R, t + dx[3:]
            r2 = residuals(R2, t2)
            if (w8 * r2 ** 2).sum() < (w8 * r ** 2).sum():
                R, t, r, lam = R2, t2, r2, lam * 0.3
                break
            lam *= 10
            if lam > 1e6:
                break
        if lam > 1e6 or np.linalg.norm(dx) < 1e-8:
            break
    return R, t, r


def assign_points(P, cand, R, t, model, faces, tol=2.5, margin=3.0):
    """Point -> plate association (one ICP-like step): a candidate point gets face k if it lies inside
    that face's rectangle (+margin) and within tol of its plate. Returns labels (-1 = none) and the
    fraction of candidates that are inside the box at all (size check of the hypothesis)."""
    X = (P - t) @ R
    half = model["half"]
    label = -np.ones(len(P), int)
    best = np.full(len(P), np.inf)
    for k, f in enumerate(faces):
        ax = f["axis"]
        d = np.abs(X[:, ax] * f["sign"] - f["offset"])
        others = [j for j in range(3) if j != ax]
        inside = np.all(np.abs(X[:, others]) <= half[others] + margin, axis=1)
        ok = cand & inside & (d < tol) & (d < best)
        label[ok], best[ok] = k, d[ok]
    in_box = np.all(np.abs(X[cand]) <= half + margin, axis=1).mean() if cand.any() else 0.0
    return label, float(in_box)


# ----------------------------------------------------------------------------------------------
# CAD edges in the images
# ----------------------------------------------------------------------------------------------
def gradient_image(img, sigma=1.5):
    """Smoothed gradient (gx, gy) and a robust scale (99th percentile of |g|) for normalising."""
    gx, gy = sobel(gauss(img.astype(np.float64), sigma))
    mag = np.hypot(gx, gy)
    return dict(gx=gx, gy=gy, scale=np.percentile(mag, 99) + 1e-9, shape=img.shape)


def bilinear(img, u, v):
    """Bilinear interpolation of img at float positions (any shape), clamped to the image."""
    H, W = img.shape
    u = np.clip(u, 0, W - 1.001)
    v = np.clip(v, 0, H - 1.001)
    u0, v0 = np.floor(u).astype(int), np.floor(v).astype(int)
    a, b = u - u0, v - v0
    return ((1 - a) * (1 - b) * img[v0, u0] + a * (1 - b) * img[v0, u0 + 1] +
            (1 - a) * b * img[v0 + 1, u0] + a * b * img[v0 + 1, u0 + 1])


def visible_edges(R, t, model, cam, shape, tol=3.0, cell_mm=2.0):
    """Indices of the CAD edge samples that the left camera can see at pose (R, t):
      1. at least one of the two adjacent mesh faces looks towards the camera (back-face culling)
      2. not hidden by other parts: z-buffer of the CAD surface samples on a coarse pixel grid
         (cell ~ cell_mm on the object), visible if not deeper than the buffer + tol mm.
    The right camera sees nearly the same (baseline 95 mm), the same set is used for both images."""
    E = model["edge_pts"] @ R.T + t
    N1 = model["edge_nrm"][:, 0] @ R.T
    N2 = model["edge_nrm"][:, 1] @ R.T
    front = (np.einsum("ij,ij->i", N1, E) < 0) | (np.einsum("ij,ij->i", N2, E) < 0)
    S = model["surface"] @ R.T + t
    z0 = np.median(S[:, 2])
    cell = max(1, int(round(cell_mm * cam["fx"] / z0)))
    H, W = shape
    Hc, Wc = H // cell + 1, W // cell + 1
    zb = np.full((Hc, Wc), np.inf)
    uv = project(S, cam)
    cu, cv = (uv[:, 0] // cell).astype(int), (uv[:, 1] // cell).astype(int)
    ok = (cu >= 0) & (cu < Wc) & (cv >= 0) & (cv < Hc) & (S[:, 2] > 0)
    np.minimum.at(zb, (cv[ok], cu[ok]), S[ok, 2])
    ue = project(E, cam)
    eu, ev = (ue[:, 0] // cell).astype(int), (ue[:, 1] // cell).astype(int)
    inimg = (ue[:, 0] >= 2) & (ue[:, 0] < W - 2) & (ue[:, 1] >= 2) & (ue[:, 1] < H - 2)
    vis = front & inimg
    vis[vis] &= E[vis, 2] <= zb[ev[vis], eu[vis]] + tol
    return np.nonzero(vis)[0]


def _edge_2d(X, D, cam, shift):
    """Projection of edge points X (camera frame, mm) into the camera shifted by `shift` mm along x
    (0 = left, baseline = right) and the unit 2D normal of the projected edge direction D."""
    Xs = X - np.array([shift, 0.0, 0.0])
    p = project(Xs, cam)
    q = project(Xs + D, cam)
    d = q - p
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-12
    return p, np.stack([-d[:, 1], d[:, 0]], 1)


def edge_score(R, t, model, cam, grads, vis=None, features_only=False):
    """Mean edge support of the visible CAD edges in both images: per sample
        min(|g| / g99, 1) * |cos(gradient, edge normal)|,
    i.e. a strong gradient perpendicular to the projected CAD edge. Random poses give ~0.1-0.2."""
    if vis is None:
        vis = visible_edges(R, t, model, cam, grads[0]["shape"])
    if features_only:                                # skip the box outline (same for every hypothesis)
        vis = vis[model["feature"][vis]]
    if len(vis) < 30:
        return 0.0, vis
    X = model["edge_pts"][vis] @ R.T + t
    D = model["edge_dir"][vis] @ R.T
    s = []
    for g, shift in zip(grads, (0.0, cam["baseline"])):
        p, n = _edge_2d(X, D, cam, shift)
        gx, gy = bilinear(g["gx"], p[:, 0], p[:, 1]), bilinear(g["gy"], p[:, 0], p[:, 1])
        mag = np.hypot(gx, gy)
        s.append(np.minimum(mag / g["scale"], 1.0) * np.abs(gx * n[:, 0] + gy * n[:, 1]) / (mag + 1e-9))
    return float(np.mean(np.concatenate(s))), vis


def search_edges(p, n, g, rng_px, min_resp=0.25):
    """1D search along the edge normal (+-rng_px, steps of max(0.5, rng_px/16) px) for the strongest gradient component
    |g . n|; sub-pixel by a parabola. Returns the offset (px) and a validity mask."""
    step = max(0.5, rng_px / 16.0)                   # coarse stages: blurred image, coarser steps (speed)
    s = np.arange(-rng_px, rng_px + 0.5 * step, step)
    U = p[:, None, 0] + s[None] * n[:, None, 0]
    V = p[:, None, 1] + s[None] * n[:, None, 1]
    resp = np.abs(bilinear(g["gx"], U, V) * n[:, None, 0] + bilinear(g["gy"], U, V) * n[:, None, 1])
    i = np.argmax(resp, axis=1)
    rows = np.arange(len(p))
    ok = (i > 0) & (i < len(s) - 1) & (resp[rows, i] > min_resp * g["scale"])
    i2 = np.clip(i, 1, len(s) - 2)
    a, b, c = resp[rows, i2 - 1], resp[rows, i2], resp[rows, i2 + 1]
    den = a - 2 * b + c
    off = np.where(den < 0, 0.5 * (a - c) / np.where(den < 0, den, -1), 0.0)
    return s[i2] + 0.5 * off, ok


def refine_edges_lm(R, t, model, cam, grads, P=None, label=None, faces=None,
                    schedule=(10, 8, 6, 5, 4, 3, 3, 3), huber_px=1.5, plane_weight=1.0):
    """Model-to-image refinement (new compared with the Rubik code). Every iteration:
      - visible CAD edge samples are projected into the left AND right image
      - along each projected edge normal the strongest gradient is searched (+-schedule[i] px)
      - Gauss-Newton step on the 6 pose parameters that moves every projection onto its found edge
        (residual = offset along the normal, px, Huber weights), plus the stereo point-to-plate
        residuals (mm, converted to px with f/Z) so the depth stays tied to the 3D points.
    The edge Jacobian is numerical (6 small pose changes), the plate Jacobian analytic.
    Returns R, t and statistics."""
    stats = {}
    for it, rng_px in enumerate(schedule):
        vis = visible_edges(R, t, model, cam, grads[0]["shape"])
        if len(vis) < 30:
            break
        X0 = model["edge_pts"][vis]
        D0 = model["edge_dir"][vis]
        rows_J, rows_r = [], []
        used = 0
        res_px = []
        for g, shift in zip(grads, (0.0, cam["baseline"])):
            X, D = X0 @ R.T + t, D0 @ R.T
            p, n = _edge_2d(X, D, cam, shift)
            off, ok = search_edges(p, n, g, rng_px)
            if ok.sum() < 20:
                continue
            p, n, off = p[ok], n[ok], off[ok]
            # numerical Jacobian of the normal displacement w.r.t. (w, t)
            J = np.zeros((len(p), 6))
            for k in range(6):
                dx = np.zeros(6)
                dx[k] = 1e-4 if k < 3 else 1e-2
                R2, t2 = expm_so3(dx[:3]) @ R, t + dx[3:]
                p2 = project(X0[ok] @ R2.T + t2 - np.array([shift, 0, 0]), cam)
                J[:, k] = np.einsum("ij,ij->i", p2 - p, n) / dx[k]
            rows_J.append(J)
            rows_r.append(off)
            res_px.append(off)
            used += len(off)
        if not rows_J:
            break
        J = np.vstack(rows_J)
        r = np.concatenate(rows_r)                   # wanted displacement along the normal
        w8 = np.where(np.abs(r) < huber_px, 1.0, huber_px / np.abs(r))
        H = J.T @ (J * w8[:, None])
        g = J.T @ (w8 * r)
        if P is not None and label is not None and (label >= 0).sum() >= 6:
            idx = np.nonzero(label >= 0)[0]
            Q, k = P[idx], label[idx]
            M = np.array([f["normal"] for f in faces])[k]
            off_m = np.array([f["offset"] for f in faces])[k]
            a = M @ R.T
            rp = np.einsum("ij,ij->i", Q - t, a) - off_m
            Jp = np.hstack([np.cross(a, Q - t), -a])
            scale = plane_weight * cam["fx"] / np.median(Q[:, 2])      # mm -> px
            wp = np.where(np.abs(rp) < 1.0, 1.0, 1.0 / np.abs(rp)) * scale ** 2
            H += Jp.T @ (Jp * wp[:, None])
            g -= Jp.T @ (wp * rp)                    # plate residual should go to 0
        dx = np.linalg.solve(H + 1e-6 * np.trace(H) / 6 * np.eye(6), g)
        R, t = expm_so3(dx[:3]) @ R, t + dx[3:]
        allr = np.concatenate(res_px)
        stats = dict(iter=it + 1, n_edge=int(used), median_abs_px=float(np.median(np.abs(allr))),
                     step_deg=float(np.degrees(np.linalg.norm(dx[:3]))), step_mm=float(np.linalg.norm(dx[3:])))
    return R, t, stats


def rot_angle_deg(R):
    return float(np.degrees(np.arccos(np.clip((np.trace(R) - 1) / 2, -1, 1))))


# ==============================================================================================
# PART C - version 2 (2026-11-15): optimised 6-DoF fit, hypothesis ranking, uncertainty, docking frame
# ==============================================================================================
# What changed compared with Part B (which is kept for comparison, see cubesat_evaluate.py):
#   - occlusion per camera: at 20 cm the left and the right camera see different parts (25 deg apart)
#   - edge search: only true local maxima of the gradient along the normal compete, a nearby edge beats
#     a slightly stronger distant one, the gradient direction has to agree with the CAD edge normal
#   - analytic Jacobian, Levenberg-Marquardt with step control, IRLS (Huber, last rounds Tukey),
#     every CAD edge sample weighted by the edge length it stands for
#   - stereo points: distance to the nearest CAD SURFACE (not to a flat plate), weighted against the
#     edges by the measured noise of both groups (inverse variance)
#   - hypothesis ranking: precision (CAD edges found in the images) x recall (image edges inside the
#     silhouette explained by the CAD) instead of precision only
#   - covariance of the pose (cluster-robust "sandwich") -> 1-sigma of the docking point and normal
#   - docking frame: full 6-DoF pose of the docking interface + approach quantities
def cam_shifts(cam):
    """x-shift (mm) of the two cameras relative to the left one: (left, right)."""
    return (0.0, cam["baseline"])


def visible_edges_cam(R, t, model, cam, shape, shift=0.0, tol=2.5, cell_mm=2.0, max_tol=12.0):
    """CAD edge samples that the camera shifted by `shift` mm along x (0 = left, baseline = right) can
    see at pose (R, t). Like visible_edges() (back-face culling + z-buffer of the CAD surface samples on
    a coarse grid), with a depth tolerance that grows with the slant of the faces at the edge:
        tol_i = tol + cell_mm * |dZ/dx| of the steeper adjacent face   (capped at max_tol)
    Inside one z-buffer cell a steep face covers a range of depths, a fixed tolerance would switch its
    own edges off at random (dashed edges on faces seen at a grazing angle)."""
    tt = t - np.array([shift, 0.0, 0.0])
    E = model["edge_pts"] @ R.T + tt
    N1 = model["edge_nrm"][:, 0] @ R.T
    N2 = model["edge_nrm"][:, 1] @ R.T
    f1 = np.einsum("ij,ij->i", N1, E) < 0
    f2 = np.einsum("ij,ij->i", N2, E) < 0
    S = model["surface"] @ R.T + tt
    z0 = np.median(S[:, 2])
    cell = max(1, int(round(cell_mm * cam["fx"] / z0)))
    H, W = shape
    Hc, Wc = H // cell + 1, W // cell + 1
    zb = np.full((Hc, Wc), np.inf)
    uv = project(S, cam)
    cu, cv = (uv[:, 0] // cell).astype(int), (uv[:, 1] // cell).astype(int)
    ok = (cu >= 0) & (cu < Wc) & (cv >= 0) & (cv < Hc) & (S[:, 2] > 0)
    np.minimum.at(zb, (cv[ok], cu[ok]), S[ok, 2])
    ue = project(E, cam)
    eu, ev = (ue[:, 0] // cell).astype(int), (ue[:, 1] // cell).astype(int)
    vis = (f1 | f2) & (ue[:, 0] >= 2) & (ue[:, 0] < W - 2) & (ue[:, 1] >= 2) & (ue[:, 1] < H - 2)

    def slope(N):                                   # depth change per mm sideways on a plane with normal N
        return np.hypot(N[:, 0], N[:, 1]) / np.maximum(np.abs(N[:, 2]), 0.05)
    sl = np.maximum(np.where(f1, slope(N1), 0.0), np.where(f2, slope(N2), 0.0))
    tol_i = np.minimum(tol + cell_mm * sl, max_tol)
    vis[vis] &= E[vis, 2] <= zb[ev[vis], eu[vis]] + tol_i[vis]
    return np.nonzero(vis)[0]


def search_edges_local(p, n, g, rng_px, min_resp=0.25, min_cos=0.8, prior=True):
    """1D search along the edge normal (+-rng_px, steps of max(0.5, rng_px/16) px) for the image edge that belongs to a
    projected CAD edge sample.
      response  = |g . n|   (gradient component along the CAD edge normal)
      candidates = local maxima of the response along the search line
      choice    = max of response * exp(-s^2 / (2 (rng/2)^2))   (prefer the nearer of two edges)
      accepted  if response > min_resp * g99, the gradient direction is within acos(min_cos) of the
                normal, and the maximum is not at the end of the search line
    Sub-pixel position from a parabola through the three responses around the maximum.
    Returns offset (px, along n), validity mask, normalised response."""
    step = max(0.5, rng_px / 16.0)                   # coarse stages: blurred image, coarser steps (speed)
    s = np.arange(-rng_px, rng_px + 0.5 * step, step)
    U = p[:, None, 0] + s[None] * n[:, None, 0]
    V = p[:, None, 1] + s[None] * n[:, None, 1]
    gx, gy = bilinear(g["gx"], U, V), bilinear(g["gy"], U, V)
    resp = np.abs(gx * n[:, None, 0] + gy * n[:, None, 1])
    if prior:
        loc = np.zeros(resp.shape, bool)
        loc[:, 1:-1] = (resp[:, 1:-1] >= resp[:, :-2]) & (resp[:, 1:-1] > resp[:, 2:])
        score = np.where(loc, resp, 0.0) * np.exp(-0.5 * (s[None] / (0.5 * rng_px)) ** 2)
    else:
        score = resp
    i = np.argmax(score, axis=1)
    rows = np.arange(len(p))
    mag = np.hypot(gx[rows, i], gy[rows, i]) + 1e-9
    ok = (i > 0) & (i < len(s) - 1) & (resp[rows, i] > min_resp * g["scale"]) & (resp[rows, i] / mag > min_cos)
    i2 = np.clip(i, 1, len(s) - 2)
    a, b, c = resp[rows, i2 - 1], resp[rows, i2], resp[rows, i2 + 1]
    den = a - 2 * b + c
    off = np.where(den < 0, 0.5 * (a - c) / np.where(den < 0, den, -1), 0.0)
    return s[i2] + step * np.clip(off, -1, 1), ok, resp[rows, i2] / g["scale"]


def edge_observations(R, t, model, cam, grads, rng_px, cams=(0, 1), per_camera=True, prior=True):
    """CAD edge -> image edge correspondences in the chosen cameras for the pose (R, t).
    Per camera a dict with
      idx  indices of the CAD edge samples (visible, matched)      n    unit 2D edge normal
      p    projection of the sample (px)                           off  found offset along n (px)
      q    matched image edge position p + off * n                 resp normalised gradient response
      all_idx / all_p / all_ok: every visible sample (also the unmatched ones), for scores and plots."""
    out = []
    shape = grads[0]["shape"]
    H, W = shape
    vis_left = None
    for ci in cams:
        g, shift = grads[ci], cam_shifts(cam)[ci]
        if per_camera:
            vis = visible_edges_cam(R, t, model, cam, shape, shift)
        else:
            vis_left = visible_edges(R, t, model, cam, shape) if vis_left is None else vis_left
            vis = vis_left
        X = model["edge_pts"][vis] @ R.T + t
        D = model["edge_dir"][vis] @ R.T
        p, n = _edge_2d(X, D, cam, shift)
        off, ok, resp = search_edges_local(p, n, g, rng_px, prior=prior)
        ok &= (p[:, 0] > 3) & (p[:, 0] < W - 4) & (p[:, 1] > 3) & (p[:, 1] < H - 4)
        out.append(dict(cam=ci, shift=shift, idx=vis[ok], p=p[ok], n=n[ok], off=off[ok],
                        q=p[ok] + off[ok, None] * n[ok], resp=resp[ok],
                        all_idx=vis, all_p=p, all_ok=ok, all_off=off))
    return out


def edge_residuals(R, t, model, cam, obs, jac=True):
    """Residual of every edge correspondence at pose (R, t): signed distance (px) along the edge normal
    from the projected CAD sample to its matched image edge,  r = n . (q - pi(R x + t - s)).
    Analytic Jacobian of the PROJECTION displacement along n w.r.t. a small pose change
    X -> exp(w) (R x) + t + dt  (rotation about the model origin):
        n . dpi = a . (w x Rx + dt),   a = (fx nx / Z, fy ny / Z, -(fx X nx + fy Y ny) / Z^2)
        => J = [Rx x a, a]   (N,6),   r(new) ~ r - J dx
    Returns r (N,), J (N,6) or None."""
    rs, Js = [], []
    for o in obs:
        Rx = model["edge_pts"][o["idx"]] @ R.T
        Xs = Rx + t - np.array([o["shift"], 0.0, 0.0])
        iz = 1.0 / Xs[:, 2]
        pr = np.stack([cam["fx"] * Xs[:, 0] * iz + cam["cx"], cam["fy"] * Xs[:, 1] * iz + cam["cy"]], 1)
        rs.append(np.einsum("ij,ij->i", o["q"] - pr, o["n"]))
        if jac:
            n = o["n"]
            a = np.stack([cam["fx"] * iz * n[:, 0], cam["fy"] * iz * n[:, 1],
                          -(cam["fx"] * Xs[:, 0] * n[:, 0] + cam["fy"] * Xs[:, 1] * n[:, 1]) * iz * iz], 1)
            Js.append(np.hstack([np.cross(Rx, a), a]))
    r = np.concatenate(rs) if rs else np.zeros(0)
    return r, (np.vstack(Js) if jac and Js else None)


# ----------------------------------------------------------------------------------------------
# stereo points against the CAD surface (voxel hash for the nearest surface sample)
# ----------------------------------------------------------------------------------------------
def build_voxels(model, size=4.0):
    """Sort the CAD surface samples into cubic voxels (`size` mm) so that the nearest sample of a point
    is found by looking only into the 27 voxels around it."""
    S = model["surface"]
    lo = S.min(0) - size
    ijk = np.floor((S - lo) / size).astype(np.int64)
    dims = ijk.max(0) + 2
    key = (ijk[:, 0] * dims[1] + ijk[:, 1]) * dims[2] + ijk[:, 2]
    order = np.argsort(key, kind="stable")
    model["vox"] = dict(lo=lo, size=size, dims=dims, key=key[order], order=order)


def nearest_surface(X, model, max_d=4.0, view=None):
    """Nearest CAD surface sample for every point X (N,3, model frame) within max_d (<= voxel size).
    view (N,3): viewing direction camera -> point in the model frame; only samples whose normal faces
    the camera (n . view < 0) are allowed, a point is never attached to the back of a plate.
    Returns sample index (-1 = none) and distance."""
    if "vox" not in model:
        build_voxels(model)
    v = model["vox"]
    S, Nn = model["surface"], model["surface_nrm"]
    ijk = np.floor((X - v["lo"]) / v["size"]).astype(np.int64)
    best_i = -np.ones(len(X), int)
    best_d = np.full(len(X), np.inf)
    dy, dz = v["dims"][1], v["dims"][2]
    for q in range(len(X)):
        cand = []
        for ax in (-1, 0, 1):
            for ay in (-1, 0, 1):
                a0, a1 = ijk[q, 0] + ax, ijk[q, 1] + ay
                if a0 < 0 or a1 < 0 or a0 >= v["dims"][0] or a1 >= dy:
                    continue
                base = (a0 * dy + a1) * dz
                k0 = base + min(max(ijk[q, 2] - 1, 0), dz - 1)
                k1 = base + min(max(ijk[q, 2] + 1, 0), dz - 1)
                i0, i1 = np.searchsorted(v["key"], k0, "left"), np.searchsorted(v["key"], k1, "right")
                if i1 > i0:
                    cand.append(v["order"][i0:i1])
        if not cand:
            continue
        c = np.concatenate(cand)
        if view is not None:
            c = c[Nn[c] @ view[q] < 0]
            if len(c) == 0:
                continue
        d = np.linalg.norm(S[c] - X[q], axis=1)
        j = int(d.argmin())
        if d[j] < max_d:
            best_i[q], best_d[q] = c[j], d[j]
    return best_i, best_d


def surface_observations(P, R, t, model, max_d=4.0):
    """Stereo point -> nearest visible CAD surface sample (one ICP association step).
    Returns dict(pt = indices into P, s = surface sample indices, d = distances)."""
    X = (P - t) @ R
    idx, d = nearest_surface(X, model, max_d, view=P @ R)
    ok = idx >= 0
    return dict(pt=np.nonzero(ok)[0], s=idx[ok], d=d[ok])


def surface_residuals(P, R, t, model, sobs, jac=True):
    """Point-to-plane residual of the stereo points against the CAD surface (mm):
        r = n_c . (P - (R s + t)),   n_c = R n_s   (> 0: the measured point lies in front of the CAD)
    J = d r / d(w, dt) = [-(R s) x n_c, -n_c]   (first order, normal kept fixed),  r(new) ~ r + J dx."""
    Rs = model["surface"][sobs["s"]] @ R.T
    nc = model["surface_nrm"][sobs["s"]] @ R.T
    r = np.einsum("ij,ij->i", P[sobs["pt"]] - Rs - t, nc)
    return r, (np.hstack([-np.cross(Rs, nc), -nc]) if jac else None)


def mad_sigma(r):
    """Robust standard deviation: 1.4826 * median absolute deviation."""
    if len(r) == 0:
        return np.nan
    return 1.4826 * float(np.median(np.abs(r - np.median(r)))) + 1e-9


def robust_weight(r, sigma, kind="huber"):
    """IRLS weights. Huber (k = 1.345 sigma): 1 inside, k/|r| outside. Tukey (c = 4.685 sigma):
    (1 - (r/c)^2)^2 inside, 0 outside (gross outliers are switched off completely)."""
    if kind == "huber":
        a = np.abs(r) / (1.345 * sigma)
        return np.where(a <= 1, 1.0, 1.0 / np.maximum(a, 1e-12))
    a = np.abs(r) / (4.685 * sigma)
    return np.where(a <= 1, (1 - a ** 2) ** 2, 0.0)


def robust_cost(r, sigma, kind="huber"):
    """rho(r) that belongs to robust_weight (for the LM accept / reject test)."""
    if kind == "huber":
        k = 1.345 * sigma
        a = np.abs(r)
        return np.where(a <= k, 0.5 * r ** 2, k * (a - 0.5 * k))
    c = 4.685 * sigma
    a = np.minimum(np.abs(r) / c, 1.0)
    return c ** 2 / 6.0 * (1 - (1 - a ** 2) ** 3)


def refine_pose(R, t, model, cam, grads, P=None, schedule=(12, 8, 6, 4, 3, 3, 2), max_iter=30,
                cams=(0, 1), per_camera=True, prior=True, length_weight=True, use_points=True,
                min_sigma_px=0.3, min_sigma_mm=0.3, tol_deg=0.01, tol_mm=0.02, history=None,
                final_kind="tukey", stop_on_convergence=True, max_d=4.0, stop_any=False, tag=None):
    """6-DoF refinement of the CAD pose on both IR images (version 2 of refine_edges_lm).

    Outer loop (like ICP): for the current pose find the correspondences
        - CAD edge sample -> image edge, 1D search along the normal, +-schedule[i] px, in every camera
          with its own occlusion test
        - stereo point -> nearest CAD surface sample
    Inner step: one Levenberg-Marquardt step on the 6 pose parameters for
        E = sum_edges  w_i rho(r_i) / sigma_e^2  +  sum_points rho(r_j) / sigma_p^2
    r_i px (edge_residuals), r_j mm (surface_residuals); sigma_e, sigma_p = robust scatter (MAD) of
    the two groups in this iteration, so both are weighted by their real noise; w_i = mm of CAD edge
    the sample stands for; rho = Huber, in the final rounds (smallest search range) Tukey.
    The step is accepted only if E decreases for the SAME correspondences (lambda / 3), otherwise
    lambda * 10 and retry. Stops when an accepted step is below tol_deg / tol_mm at the last range.
    history: optional list, gets one dict per iteration (for the convergence plot).
    Returns R, t, stats."""
    lam = 1e-3
    stats = dict(iter=0, converged=False)
    sched = list(schedule) + [schedule[-1]] * max(0, max_iter - len(schedule))
    use_points = use_points and P is not None and len(P) >= 6
    for it, rng_px in enumerate(sched[:max_iter]):
        final = it >= len(schedule) - 1                  # the last scheduled range (and its repetitions)
        kind = final_kind if final else "huber"
        obs = edge_observations(R, t, model, cam, grads, rng_px, cams, per_camera, prior)
        n_e = [len(o["idx"]) for o in obs]
        if sum(n_e) < 30:
            break
        r, J = edge_residuals(R, t, model, cam, obs)
        w_len = np.concatenate([model["edge_len"][o["idx"]] for o in obs]) if length_weight else np.ones(len(r))
        sig_e = max(mad_sigma(r), min_sigma_px)
        w = w_len * robust_weight(r, sig_e, kind) / sig_e ** 2
        H = J.T @ (J * w[:, None])
        g = J.T @ (w * r)
        cost = float((w_len * robust_cost(r, sig_e, kind)).sum() / sig_e ** 2)
        sobs, sig_p, n_p = None, np.nan, 0
        if use_points:
            sobs = surface_observations(P, R, t, model, max_d=max_d)
            if len(sobs["pt"]) >= 6:
                rp, Jp = surface_residuals(P, R, t, model, sobs)
                sig_p = max(mad_sigma(rp), min_sigma_mm)
                wp = robust_weight(rp, sig_p, "huber") / sig_p ** 2
                H += Jp.T @ (Jp * wp[:, None])
                g -= Jp.T @ (wp * rp)
                cost += float(robust_cost(rp, sig_p, "huber").sum() / sig_p ** 2)
                n_p = len(rp)
            else:
                sobs = None
        accepted = False
        for _ in range(8):
            dx = np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-12 * np.eye(6), g)
            R2, t2 = expm_so3(dx[:3]) @ R, t + dx[3:]
            r2, _ = edge_residuals(R2, t2, model, cam, obs, jac=False)
            c2 = float((w_len * robust_cost(r2, sig_e, kind)).sum() / sig_e ** 2)
            if sobs is not None:
                rp2, _ = surface_residuals(P, R2, t2, model, sobs, jac=False)
                c2 += float(robust_cost(rp2, sig_p, "huber").sum() / sig_p ** 2)
            if c2 < cost:
                accepted = True
                lam = max(lam / 3.0, 1e-7)
                break
            lam = min(lam * 10.0, 1e7)
        step_deg = float(np.degrees(np.linalg.norm(dx[:3]))) if accepted else 0.0
        step_mm = float(np.linalg.norm(dx[3:])) if accepted else 0.0
        if accepted:
            R, t = R2, t2
        stats = dict(iter=it + 1, converged=False, n_edge=int(sum(n_e)), n_edge_left=int(n_e[0]),
                     n_edge_right=int(n_e[-1]) if len(n_e) > 1 else 0,
                     median_abs_px=float(np.median(np.abs(r))), sigma_edge_px=float(sig_e),
                     n_points=int(n_p), sigma_points_mm=float(sig_p), cost=cost, cost_after=c2 if accepted else cost,
                     lam=float(lam), step_deg=step_deg, step_mm=step_mm, search_px=int(rng_px), tag=tag)
        if history is not None:
            history.append(dict(stats, R=R.copy(), t=t.copy()))
        if (final or stop_any) and stop_on_convergence and (not accepted or (step_deg < tol_deg and step_mm < tol_mm)):
            stats["converged"] = True
            break
    return R, t, stats


# coarse-to-fine: (sigma of the gradient filter [px], search range along the normal [px], iterations)
PYRAMID = ((6.0, 24, 20), (3.5, 14, 20), (2.0, 8, 20))


def gradient_pyramid(imgs, stages=PYRAMID):
    """Gradient images of every image for every stage sigma: {sigma: [grad_left, grad_right]}."""
    return {s: [gradient_image(im, s) for im in imgs] for s, _, _ in stages}


def refine_pose_pyramid(R, t, model, cam, pyr, P=None, stages=PYRAMID, point_range=0.45, tol_deg=0.05, tol_mm=0.05, **kw):
    """refine_pose() in several stages with increasingly sharp gradient images. With heavily blurred
    images a CAD edge is attracted by an image edge many pixels away (wide basin of convergence, a start
    error of 20 px is fine), later stages sharpen the match. Each stage runs Levenberg-Marquardt
    iterations (at most n) with a constant search range until the step is below tol_deg / tol_mm; the association radius of the stereo
    points to the CAD surface grows with it (point_range mm per px of search range, limited to 4..14 mm). pyr = gradient_pyramid(images).
    Returns R, t and the stats of the last stage."""
    st = {}
    for sigma, rng_px, n in stages:
        R, t, st = refine_pose(R, t, model, cam, pyr[sigma], P=P, schedule=(rng_px,) * n, max_iter=n,
                               final_kind="huber", stop_on_convergence=True, stop_any=True, tol_deg=tol_deg, tol_mm=tol_mm, tag=sigma,
                               max_d=min(max(4.0, point_range * rng_px), 14.0), **kw)
    return R, t, st


# ----------------------------------------------------------------------------------------------
# uncertainty of the pose
# ----------------------------------------------------------------------------------------------
def pose_covariance(R, t, model, cam, grads, P=None, rng_px=2, cams=(0, 1), block_mm=20.0):
    """6x6 covariance of the pose parameters (w about the model origin [rad], t [mm]) at the solution.
    Edge samples along one CAD edge share their errors (blur, CAD vs. real part, a wrong neighbouring
    edge), so they are NOT independent and sigma^2 (J^T W J)^-1 would be far too optimistic.
    Cluster-robust "sandwich" estimator instead:
        C = H^-1 ( sum_b g_b g_b^T ) H^-1 * B / (B - 6),    g_b = sum_{i in block b} w_i J_i r_i
    with blocks = CAD edge samples in the same block_mm cube of the model and the same camera;
    every stereo point is its own block. H = J^T W J as in refine_pose.
    Returns C, info (sigmas, number of blocks, the plain (J^T W J)^-1 for comparison)."""
    obs = edge_observations(R, t, model, cam, grads, rng_px, cams)
    r, J = edge_residuals(R, t, model, cam, obs)
    sig_e = max(mad_sigma(r), 0.3)
    idx = np.concatenate([o["idx"] for o in obs])
    camid = np.concatenate([np.full(len(o["idx"]), o["cam"]) for o in obs])
    w = model["edge_len"][idx] * robust_weight(r, sig_e, "tukey") / sig_e ** 2
    H = J.T @ (J * w[:, None])
    G = J * (w * r)[:, None]                                    # per-sample gradient contributions
    cell = np.floor((model["edge_pts"][idx] + 500.0) / block_mm).astype(np.int64)
    key = ((cell[:, 0] * 1000 + cell[:, 1]) * 1000 + cell[:, 2]) * 2 + camid
    _, inv = np.unique(key, return_inverse=True)
    nb = inv.max() + 1
    Gb = np.zeros((nb, 6))
    np.add.at(Gb, inv, G)
    M = Gb.T @ Gb
    n_p, sig_p = 0, np.nan
    if P is not None and len(P) >= 6:
        sobs = surface_observations(P, R, t, model)
        if len(sobs["pt"]) >= 6:
            rp, Jp = surface_residuals(P, R, t, model, sobs)
            sig_p = max(mad_sigma(rp), 0.3)
            wp = robust_weight(rp, sig_p, "huber") / sig_p ** 2
            H += Jp.T @ (Jp * wp[:, None])
            Gp = -Jp * (wp * rp)[:, None]
            M += Gp.T @ Gp
            n_p = len(rp)
            nb += n_p
    Hi = np.linalg.inv(H)
    C = Hi @ M @ Hi * nb / max(nb - 6, 1)
    return C, dict(sigma_edge_px=float(sig_e), sigma_points_mm=float(sig_p), n_edge=int(len(r)),
                   n_points=int(n_p), n_blocks=int(nb), C_naive=Hi)


def propagate_point(C, R, x_model):
    """Covariance (3x3, mm^2, camera frame) of the camera-frame position of the model point x_model:
    X = exp(w)(R x) + t  ->  dX = -[R x]x dw + dt."""
    A = np.hstack([-skew(R @ x_model), np.eye(3)])
    return A @ C @ A.T


def propagate_direction(C, R, d_model):
    """Covariance (3x3, rad^2) of the camera-frame unit direction R d: dn = -[R d]x dw. Rank 2 (the
    direction can only tilt); the square roots of its two non-zero eigenvalues are the 1-sigma tilt
    angles. Returns the covariance and (sigma_max, sigma_min) in degrees."""
    A = np.hstack([-skew(R @ d_model), np.zeros((3, 3))])
    Cn = A @ C @ A.T
    ev = np.sort(np.maximum(np.linalg.eigvalsh(Cn), 0))[::-1]
    return Cn, (float(np.degrees(np.sqrt(ev[0]))), float(np.degrees(np.sqrt(ev[1]))))


# ----------------------------------------------------------------------------------------------
# hypothesis ranking: precision x recall
# ----------------------------------------------------------------------------------------------
def edge_map(g, lo=0.3):
    """Thin image edges: non-maximum suppression of |gradient| along the gradient direction (the core
    of Canny) and a threshold lo * g99. Boolean map."""
    gx, gy = g["gx"], g["gy"]
    mag = np.hypot(gx, gy)
    H, W = mag.shape
    vv, uu = np.mgrid[0:H, 0:W].astype(float)
    nx, ny = gx / (mag + 1e-9), gy / (mag + 1e-9)
    m1 = bilinear(mag, uu + nx, vv + ny)
    m2 = bilinear(mag, uu - nx, vv - ny)
    return (mag >= m1) & (mag > m2) & (mag > lo * g["scale"])


def distance_transform(mask, rmax=8):
    """Euclidean distance (px) to the nearest True pixel, truncated at rmax. Two separable passes:
    1) distance inside every row, 2) min over the rows above / below of sqrt(row_dist^2 + dy^2)."""
    INF = 1e6
    d = np.where(mask, 0.0, INF)
    for s in range(1, rmax + 1):
        d[:, s:] = np.minimum(d[:, s:], np.where(mask[:, :-s], float(s), INF))
        d[:, :-s] = np.minimum(d[:, :-s], np.where(mask[:, s:], float(s), INF))
    d2 = d * d
    out = d2.copy()
    for s in range(1, rmax + 1):
        out[s:] = np.minimum(out[s:], d2[:-s] + s * s)
        out[:-s] = np.minimum(out[:-s], d2[s:] + s * s)
    return np.sqrt(np.minimum(out, float(rmax * rmax)))


def render_edges(R, t, model, cam, shape, shift, vis):
    """Boolean image of the projected visible CAD edge samples (3 sub-samples per sample -> ~1 px)."""
    X0, D0, hl = model["edge_pts"][vis], model["edge_dir"][vis], model["edge_len"][vis] / 3.0
    pts = np.concatenate([X0 - D0 * hl[:, None], X0, X0 + D0 * hl[:, None]])
    p = project(pts @ R.T + t - np.array([shift, 0.0, 0.0]), cam)
    u, v = np.round(p[:, 0]).astype(int), np.round(p[:, 1]).astype(int)
    ok = (u >= 0) & (u < shape[1]) & (v >= 0) & (v < shape[0])
    m = np.zeros(shape, bool)
    m[v[ok], u[ok]] = True
    return m


def silhouette(R, t, model, cam, shape, shift, cell=3):
    """Mask of the pixels covered by the CAD body (surface samples splatted on a cell x cell grid)."""
    p = project(model["surface"] @ R.T + t - np.array([shift, 0.0, 0.0]), cam)
    u, v = (p[:, 0] // cell).astype(int), (p[:, 1] // cell).astype(int)
    Hc, Wc = shape[0] // cell + 1, shape[1] // cell + 1
    ok = (u >= 0) & (u < Wc) & (v >= 0) & (v < Hc)
    m = np.zeros((Hc, Wc), bool)
    m[v[ok], u[ok]] = True
    return np.kron(m, np.ones((cell, cell), bool))[:shape[0], :shape[1]]


def precision_recall(R, t, model, cam, grads, emaps, tol_px=2.0, tol_outline_px=3.0, debug=None):
    """How well a pose explains the two images, judged only on what differs between the 24 hypotheses:
    the FEATURE edges inside the faces (pocket, holes, chips). The box outline and the rails fit every
    hypothesis and are left out on both sides.
    precision: support of the visible CAD feature edges by the image gradient,
               mean of min(|g|/g99, 1) * |cos(g, edge normal)|, weighted by edge length, both cameras,
               each with its own occlusion test
    recall:    share of the image edge pixels inside the CAD silhouette (weighted by gradient strength,
               pixels within tol_outline_px of a projected outline edge excluded) that lie within
               tol_px of a projected CAD feature edge. A wrong orientation leaves the real edges of
               the face (pocket, holes) unexplained.
    Returns precision, recall."""
    pn = pd = rn = rd = 0.0
    for ci, (g, em) in enumerate(zip(grads, emaps)):
        shift = cam_shifts(cam)[ci]
        vis = visible_edges_cam(R, t, model, cam, g["shape"], shift)
        isf = model["feature"][vis]
        f = vis[isf]
        if len(f) >= 10:
            X = model["edge_pts"][f] @ R.T + t
            D = model["edge_dir"][f] @ R.T
            p, n = _edge_2d(X, D, cam, shift)
            gx, gy = bilinear(g["gx"], p[:, 0], p[:, 1]), bilinear(g["gy"], p[:, 0], p[:, 1])
            mag = np.hypot(gx, gy)
            s = np.minimum(mag / g["scale"], 1.0) * np.abs(gx * n[:, 0] + gy * n[:, 1]) / (mag + 1e-9)
            w = model["edge_len"][f]
            pn += float((w * s).sum())
            pd += float(w.sum())
        mf = render_edges(R, t, model, cam, g["shape"], shift, f)
        mo = render_edges(R, t, model, cam, g["shape"], shift, vis[~isf])
        sil = silhouette(R, t, model, cam, g["shape"], shift)
        vv, uu = np.nonzero(sil)
        if len(vv) == 0:
            continue
        v0, v1 = max(vv.min() - 12, 0), min(vv.max() + 12, sil.shape[0])
        u0, u1 = max(uu.min() - 12, 0), min(uu.max() + 12, sil.shape[1])
        dtf = distance_transform(mf[v0:v1, u0:u1])
        dto = distance_transform(mo[v0:v1, u0:u1])
        e = em[v0:v1, u0:u1] & sil[v0:v1, u0:u1] & (dto > tol_outline_px)
        wgt = np.minimum(np.hypot(g["gx"], g["gy"])[v0:v1, u0:u1] / g["scale"], 1.0)
        rn += float((wgt * (dtf < tol_px))[e].sum())
        rd += float(wgt[e].sum())
        if debug is not None:
            debug.append(dict(cam=ci, box=(u0, v0, u1, v1), dt=dtf, edges=e, explained=e & (dtf < tol_px),
                              feature_edges=mf[v0:v1, u0:u1], outline_edges=mo[v0:v1, u0:u1], sil=sil[v0:v1, u0:u1]))
    return pn / max(pd, 1e-9), rn / max(rd, 1e-9)


# ----------------------------------------------------------------------------------------------
# docking frame
# ----------------------------------------------------------------------------------------------
def docking_frame(R, t, model):
    """Pose of the docking interface in the left IR camera frame.
    Docking frame D (model axes: x_D = +Y rail axis = long side of the pocket, y_D = -Z, z_D = -X =
    outward normal of the docking face), origin = centre of the pocket opening.
    Returns T (4x4, camera <- docking frame), and a dict of approach quantities:
      range_mm            distance camera -> docking point
      bearing_deg         (azimuth, elevation) of the docking point as seen by the camera
      camera_in_dock_mm   camera position in the docking frame: z = stand-off along the docking axis,
                          (x, y) = lateral offset from the docking axis
      lateral_offset_mm   length of that (x, y) offset
      approach_angle_deg  angle between the camera optical axis and the inward docking axis (-z_D);
                          0 = looking straight into the pocket
      facing_cos          cos between the outward normal and the direction docking point -> camera
      roll_pitch_yaw_deg  attitude of the docking frame relative to the aligned attitude
                          (x_D = x_cam, y_D = -y_cam, z_D = -z_cam), Z-Y-X Euler angles"""
    M = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])   # columns: x_D, y_D, z_D in model axes
    Rd = R @ M
    pd = R @ model["dock_point"] + t
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = Rd, pd
    rng = float(np.linalg.norm(pd))
    cam_in_dock = -Rd.T @ pd
    Ra = Rd @ np.diag([1.0, -1.0, -1.0])                 # identity when perfectly aligned
    yaw = np.degrees(np.arctan2(Ra[0, 2], Ra[2, 2]))     # about camera y
    pitch = np.degrees(-np.arcsin(np.clip(Ra[1, 2], -1, 1)))   # about camera x
    roll = np.degrees(np.arctan2(Ra[1, 0], Ra[1, 1]))    # about the optical axis
    info = dict(range_mm=rng,
                bearing_deg=[float(np.degrees(np.arctan2(pd[0], pd[2]))), float(np.degrees(np.arctan2(-pd[1], np.hypot(pd[0], pd[2]))))],
                camera_in_dock_mm=cam_in_dock.tolist(), lateral_offset_mm=float(np.hypot(cam_in_dock[0], cam_in_dock[1])),
                approach_angle_deg=float(np.degrees(np.arccos(np.clip(-Rd[2, 2], -1, 1)))),
                facing_cos=float(Rd[:, 2] @ (-pd / rng)),
                roll_pitch_yaw_deg=[float(roll), float(pitch), float(yaw)])
    return T, info


# ----------------------------------------------------------------------------------------------
# small helpers for the main script and the figures
# ----------------------------------------------------------------------------------------------
MATCH_STATUS = ("matched", "no peak", "low ZNCC", "ambiguous", "failed L/R")


def match_corners_status(L, R, pts, half=7, dmin=20, dmax=450, min_zncc=0.8, min_unique=0.05,
                         excl=3, lr_tol=1.0):
    """match_corners() (same tests, same result) that also reports what happened to EVERY corner:
    status code (index into MATCH_STATUS), best ZNCC and its disparity. For the debug figures."""
    L = L.astype(np.float64)
    R = R.astype(np.float64)
    status = np.ones(len(pts), int)
    best_s = np.full(len(pts), np.nan)
    best_d = np.full(len(pts), np.nan)
    out = []
    for i, (u, v) in enumerate(pts):
        r = zncc_row(L, R, u, v, half, dmin, dmax, +1)
        if r is None:
            continue
        disp, best, second = best_peak(*r, excl)
        best_s[i] = best
        if disp is None:
            continue
        best_d[i] = disp
        if best < min_zncc:
            status[i] = 2
            continue
        if best - second < min_unique:
            status[i] = 3
            continue
        back = zncc_row(R, L, u - disp, v, half, dmin, dmax, -1)
        bd = best_peak(*back, excl)[0] if back is not None else None
        if bd is None or abs(bd - disp) > lr_tol:
            status[i] = 4
            continue
        status[i] = 0
        out.append((u, v, disp, best))
    st = dict(corners=len(pts), no_peak=int((status == 1).sum()), low_score=int((status == 2).sum()),
              ambiguous=int((status == 3).sum()), failed_lr=int((status == 4).sum()), matched=len(out))
    return np.array(out).reshape(-1, 4), st, dict(status=status, zncc=best_s, disp=best_d)


def depth_sigma(Z, cam, sigma_d=0.25):
    """1-sigma depth error (mm) of a triangulated point at depth Z for a disparity error sigma_d (px):
    Z = f B / d  ->  sigma_Z = Z^2 / (f B) * sigma_d."""
    return Z ** 2 / (cam["fx"] * cam["baseline"]) * sigma_d


def euler_zyx_deg(R):
    """Rotation matrix -> (yaw about z, pitch about y, roll about x) in degrees, R = Rz Ry Rx."""
    return (float(np.degrees(np.arctan2(R[1, 0], R[0, 0]))),
            float(np.degrees(-np.arcsin(np.clip(R[2, 0], -1, 1)))),
            float(np.degrees(np.arctan2(R[2, 1], R[2, 2]))))


def box_corners(model):
    """The 8 corners of the bounding box of the CAD body (model frame) and its 12 edges (index pairs)."""
    h = model["half"]
    C = np.array([[sx * h[0], sy * h[1], sz * h[2]] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    E = [(a, b) for a in range(8) for b in range(a + 1, 8) if np.sum(np.abs(C[a] - C[b]) > 1e-9) == 1]
    return C, E
