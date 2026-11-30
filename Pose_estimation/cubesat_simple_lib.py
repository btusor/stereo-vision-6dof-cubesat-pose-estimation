"""Simple orientation choice for the CubeSat: CAD edges against image edges (numpy only).

Used by cubesat_simple.py. Steps 1-6 of the pipeline (corners, stereo matching, triangulation, DBSCAN,
RANSAC plates, the 24 box hypotheses) come unchanged from cubesat_pose_lib.py. This file adds:

  image_edges()     edges of the IR image: own Gaussian + Sobel gradient, non-maximum suppression along
                    the gradient direction, threshold -> thin edge map + its distance transform
  visible_cad()     the CAD edges (mesh edges with a dihedral angle > 35 deg, from cubesat_model.py)
                    that a camera sees at a pose, projected into its image
  edge_fit()        the score of one pose in [0, 1]:
                        precision = share of the projected CAD edge length that lies on an image edge
                        recall    = share of the image edge pixels on the satellite that lie on a CAD edge
                        score     = precision * recall
                    "lies on" is soft: a distance d (px) counts exp(-d^2 / (2 sigma^2))
  refine_chamfer()  optional short refinement: Gauss-Newton that moves the pose so that the projected
                    CAD edges come closer to the image edges (minimises the distances read from the
                    distance transform)
No OpenCV here; cv2 is only used in the scripts for reading images and drawing.
"""
import numpy as np

import cubesat_pose_lib as pl

SIGMA_PX = 2.0          # px, tolerance of the soft "on an edge" test
EDGE_LO = 0.3           # edge threshold as a share of the 99th percentile of the gradient magnitude
DT_MAX = 15             # px, the distance transform is cut here (further = "no edge nearby")


# ----------------------------------------------------------------------------------------------
# image edges
# ----------------------------------------------------------------------------------------------
def image_edges(img, sigma=1.5, lo=EDGE_LO, dt_max=DT_MAX):
    """Thin edges of a grayscale image:
      1. gradient: Gaussian smoothing (sigma px) + Sobel -> gx, gy, magnitude |g|
      2. non-maximum suppression: a pixel is kept only if |g| is not smaller than at its two
         neighbours along the gradient direction (one pixel wide ridges, the core of Canny)
      3. threshold: |g| > lo * g99, g99 = 99th percentile of |g| (independent of the exposure)
    Returns a dict with the gradient, the boolean edge map and its distance transform (px)."""
    g = pl.gradient_image(img, sigma)
    mag = np.hypot(g["gx"], g["gy"])
    edges = pl.edge_map(g, lo)
    dt = pl.distance_transform(edges, dt_max)
    return dict(g=g, mag=mag, edges=edges, dt=dt, shape=img.shape, g99=g["scale"])


# ----------------------------------------------------------------------------------------------
# CAD edges in an image
# ----------------------------------------------------------------------------------------------
def visible_cad(R, t, model, cam, shape, ci):
    """Visible CAD edge samples of camera ci (0 left, 1 right) at pose (R, t): indices, pixel positions,
    edge length per sample (mm). Visibility = back-face test + z-buffer (cubesat_pose_lib)."""
    shift = pl.cam_shifts(cam)[ci]
    vis = pl.visible_edges_cam(R, t, model, cam, shape, shift)
    X = model["edge_pts"][vis] @ R.T + t - np.array([shift, 0.0, 0.0])
    return vis, pl.project(X, cam), model["edge_len"][vis]


def lookup(img, p):
    """Nearest-pixel value of img at the float pixel positions p (N,2), clamped to the image."""
    u = np.clip(np.round(p[:, 0]).astype(int), 0, img.shape[1] - 1)
    v = np.clip(np.round(p[:, 1]).astype(int), 0, img.shape[0] - 1)
    return img[v, u]


# ----------------------------------------------------------------------------------------------
# the score of one pose
# ----------------------------------------------------------------------------------------------
def edge_fit(R, t, model, cam, ims, sigma=SIGMA_PX, debug=None):
    """Precision, recall and score = precision * recall of the pose (R, t) over both cameras.
      precision = sum_i w_i exp(-d_i^2 / 2 sigma^2) / sum_i w_i
                  d_i = distance of the projected CAD edge sample i to the nearest image edge pixel,
                  w_i = CAD edge length of the sample (mm)
      recall    = mean_e exp(-delta_e^2 / 2 sigma^2) over the image edge pixels e inside the projected
                  CAD silhouette, delta_e = distance to the nearest projected CAD edge
    Precision alone favours a hypothesis that puts few edges onto some texture; recall alone favours one
    that draws edges everywhere. The product is high only if both are."""
    pn = pd = rn = rd = 0.0
    k = lambda d: np.exp(-d ** 2 / (2.0 * sigma ** 2))
    for ci, im in enumerate(ims):
        vis, p, w = visible_cad(R, t, model, cam, im["shape"], ci)
        if len(vis) == 0:
            continue
        d = lookup(im["dt"], p)
        pn += float((w * k(d)).sum())
        pd += float(w.sum())
        # recall: image edges inside the silhouette, distance to the rendered CAD edges (in a crop)
        shift = pl.cam_shifts(cam)[ci]
        sil = pl.silhouette(R, t, model, cam, im["shape"], shift)
        vv, uu = np.nonzero(sil)
        if len(vv) == 0:
            continue
        v0, v1 = max(vv.min() - 4, 0), min(vv.max() + 5, sil.shape[0])
        u0, u1 = max(uu.min() - 4, 0), min(uu.max() + 5, sil.shape[1])
        cad = pl.render_edges(R, t, model, cam, im["shape"], shift, vis)[v0:v1, u0:u1]
        dcad = pl.distance_transform(cad, DT_MAX)
        e = im["edges"][v0:v1, u0:u1] & sil[v0:v1, u0:u1]
        rn += float(k(dcad[e]).sum())
        rd += float(e.sum())
        if debug is not None:
            debug.append(dict(cam=ci, p=p, d=d, w=w, box=(u0, v0, u1, v1), edges=e, dcad=dcad, cad=cad))
    prec = pn / max(pd, 1e-9)
    rec = rn / max(rd, 1e-9)
    return dict(precision=prec, recall=rec, score=prec * rec)


# ----------------------------------------------------------------------------------------------
# optional: short refinement on the distance transform (chamfer matching)
# ----------------------------------------------------------------------------------------------
def refine_chamfer(R, t, model, cam, ims, iters=15, sigmas=(4.0, 3.0, SIGMA_PX), vis_every=5, lam=1e-3):
    """Short refinement that increases the precision term of the score directly. Residual of CAD edge
    sample i in camera c is its distance to the nearest image edge (px),
        r_i = D_c(pi(R x_i + t - s_c)),
    minimised with iteratively reweighted Gauss-Newton and the weight
        w_i = l_i exp(-r_i^2 / (2 sigma^2))        (l_i = edge length of the sample)
    A sample far from every image edge (an edge the camera does not see, e.g. low contrast) gets almost
    no weight, so it cannot pull the pose. This is the same kernel as in the score: minimising the
    weighted squared distances maximises sum_i l_i exp(-r_i^2 / 2 sigma^2). sigma shrinks over the
    iterations (sigmas, spread evenly) to widen the basin first and sharpen the fit at the end.
    Jacobian: grad D (central differences of the distance transform) times the derivative of the
    projection, with the pose update R <- R(omega) R, t <- t + dt. Returns R, t, history."""
    hist = []
    vis = None
    for it in range(iters):
        sig = sigmas[min(it * len(sigmas) // iters, len(sigmas) - 1)]
        if it % vis_every == 0:
            vis = [pl.visible_edges_cam(R, t, model, cam, im["shape"], pl.cam_shifts(cam)[ci])
                   for ci, im in enumerate(ims)]
        H = np.zeros((6, 6))
        b = np.zeros(6)
        cost, n = 0.0, 0
        for ci, im in enumerate(ims):
            s = np.array([pl.cam_shifts(cam)[ci], 0.0, 0.0])
            Xm = model["edge_pts"][vis[ci]]
            RX = Xm @ R.T
            X = RX + t - s
            p = pl.project(X, cam)
            D = pl.bilinear(im["dt"], p[:, 0], p[:, 1])
            ok = D < 3.0 * sig
            if ok.sum() < 10:
                continue
            gu = 0.5 * (pl.bilinear(im["dt"], p[:, 0] + 1, p[:, 1]) - pl.bilinear(im["dt"], p[:, 0] - 1, p[:, 1]))
            gv = 0.5 * (pl.bilinear(im["dt"], p[:, 0], p[:, 1] + 1) - pl.bilinear(im["dt"], p[:, 0], p[:, 1] - 1))
            Xo, RXo, D, gu, gv = X[ok], RX[ok], D[ok], gu[ok], gv[ok]
            Z = Xo[:, 2]
            # c = d r / d X (chain rule through the pinhole projection)
            c = np.stack([cam["fx"] * gu / Z, cam["fy"] * gv / Z,
                          -(cam["fx"] * Xo[:, 0] * gu + cam["fy"] * Xo[:, 1] * gv) / Z ** 2], 1)
            J = np.hstack([np.cross(RXo, c), c])          # d r / d (omega, dt)
            w = model["edge_len"][vis[ci]][ok] * np.exp(-D ** 2 / (2.0 * sig ** 2))
            H += (J * w[:, None]).T @ J
            b += (J * w[:, None]).T @ D
            cost += float((w * D ** 2).sum())   # weighted, for the convergence plot
            n += int(ok.sum())
        if n < 20:
            break
        dx = -np.linalg.solve(H + lam * np.diag(np.diag(H)) + 1e-9 * np.eye(6), b)
        R = pl.expm_so3(dx[:3]) @ R
        t = t + dx[3:]
        hist.append(dict(cost=cost / max(n, 1), n=n, step_deg=float(np.degrees(np.linalg.norm(dx[:3]))),
                         step_mm=float(np.linalg.norm(dx[3:]))))
        hist[-1]["sigma"] = sig
        if sig == sigmas[-1] and hist[-1]["step_deg"] < 0.01 and hist[-1]["step_mm"] < 0.02:
            break
    return R, t, hist
