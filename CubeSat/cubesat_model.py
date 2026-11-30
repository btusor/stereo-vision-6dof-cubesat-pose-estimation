"""
CubeSat model from the measured CAD (../Models/DTU_CubeSat.STL), numpy only.

Run it directly (VS Code play button) to rebuild cubesat_model.json and a preview image; the pose
script calls build_model() itself, so the json is only for looking at / for the report.

What is derived from the STL (all in mm, MODEL frame = STL axes, origin at the bounding-box centre):
  - outer face planes: for each of the 6 directions +-X, +-Y, +-Z the plane offset of the largest flat
    area near the outside (the plate surface where the stereo points land; rails/screw heads stick out)
  - half extents of the body (the rectangle a point on a face must lie in)
  - sharp edges: mesh edges where the two triangles meet at > EDGE_ANGLE_DEG, sampled every EDGE_STEP mm,
    with the two adjacent face normals (for back-face culling) -> used to score / refine the pose
    against the image gradients
  - surface samples (~1 per SURF_AREA mm^2) -> z-buffer for the occlusion test of the edges
  - docking target: centre + outward normal of the rectangular pocket on the -X face

Faces of the real satellite (from the CAD renders and the photos):
  -X docking face: glossy black paint, aluminium U-channel pocket 62.1 x 21.4 mm (the grasp target)
  +X aluminium/brass plate, 4 big corner holes + square through-hole
  +Y end: copper PCB with a small green chip, rail feet in the corners ("top" in our captures)
  -Y end: solar panel (two black halves + copper strip in the middle)
  +Z brown/copper PCB side, -Z aluminium plate with the round green window
Y is the rail axis (113.4 mm).
"""
import json
import os

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
STL_PATH = os.path.join(HERE, "..", "Models", "DTU_CubeSat.STL")
JSON_PATH = os.path.join(HERE, "cubesat_model.json")

EDGE_ANGLE_DEG = 35.0      # dihedral angle above which a mesh edge counts as a real (visible) edge
EDGE_STEP = 1.0            # mm between edge samples
MIN_EDGE_LEN = 0.3         # mm, shorter sharp edges (tessellation noise) are ignored
FEATURE_MARGIN = 8.0       # mm, edge samples closer than this to two outer faces = box outline
SURF_AREA = 1.0            # mm^2 per surface sample (z-buffer)

FACE_NAMES = {(0, -1): "-X dock", (0, 1): "+X 4holes", (1, 1): "+Y top PCB",
              (1, -1): "-Y solar", (2, 1): "+Z PCB side", (2, -1): "-Z round window"}

# docking pocket, measured on the STL (STL coordinates, before centring), see docking_target.json
DOCK_STL = np.array([1.6, 67.05, 52.0])
DOCK_NORMAL = np.array([-1.0, 0.0, 0.0])
DOCK_SIZE = (62.1, 21.4)   # mm, along Y and Z


def read_stl(path):
    """Binary STL -> (N,3,3) triangle vertices and (N,3) unit normals (recomputed from the vertices)."""
    data = open(path, "rb").read()
    if data[:5] == b"solid" and b"facet" in data[:400]:
        raise SystemExit(f"{path} is an ASCII STL, export it as binary")
    n = int(np.frombuffer(data[80:84], np.uint32)[0])
    rec = np.frombuffer(data[84:84 + 50 * n], dtype=np.dtype([("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")]))
    T = rec["v"].astype(np.float64)
    N = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    area = 0.5 * np.linalg.norm(N, axis=1)
    N = N / (2 * area[:, None] + 1e-12)
    return T, N, area


def face_planes(T, N, area, lo, hi, depth=8.0):
    """Offset of the outer plate of each of the 6 faces (model frame before centring).
    Among the triangles whose normal points along the direction and that lie within `depth` mm of the
    outermost point, the plane offset carrying the largest total area wins (1/10 mm bins)."""
    planes = {}
    C = T.mean(1)
    for ax in range(3):
        for s in (1, -1):
            m = (N[:, ax] * s > 0.999)
            outer = hi[ax] if s > 0 else lo[ax]
            m &= np.abs(C[:, ax] - outer) < depth
            off = np.round(C[m, ax], 1)
            vals, inv = np.unique(off, return_inverse=True)
            a = np.bincount(inv, weights=area[m])
            planes[(ax, s)] = float(vals[np.argmax(a)])
    return planes


def sharp_edges(T, N):
    """Mesh edges whose two triangles meet at more than EDGE_ANGLE_DEG. Returns (M,2,3) segments and
    (M,2,3) the two adjacent normals."""
    V = np.round(T.reshape(-1, 3), 3)
    uniq, inv = np.unique(V, axis=0, return_inverse=True)
    F = inv.reshape(-1, 3)
    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
    tri = np.tile(np.arange(len(F)), 3)
    E = np.sort(E, axis=1)
    order = np.lexsort((E[:, 1], E[:, 0]))
    E, tri = E[order], tri[order]
    same = np.all(E[1:] == E[:-1], axis=1)               # watertight mesh: every edge appears twice
    i = np.nonzero(same)[0]
    n1, n2 = N[tri[i]], N[tri[i + 1]]
    sharp = np.einsum("ij,ij->i", n1, n2) < np.cos(np.radians(EDGE_ANGLE_DEG))
    seg = uniq[E[i[sharp]]]
    length = np.linalg.norm(seg[:, 1] - seg[:, 0], axis=1)
    keep = length >= MIN_EDGE_LEN
    return seg[keep], np.stack([n1[sharp][keep], n2[sharp][keep]], 1)


def sample_edges(seg, nrm):
    """Points every EDGE_STEP mm along the sharp edges + unit direction + the 2 adjacent normals."""
    P, D, NN, W = [], [], [], []
    for (a, b), nn in zip(seg, nrm):
        L = np.linalg.norm(b - a)
        k = max(1, int(L / EDGE_STEP))
        s = (np.arange(k) + 0.5) / k
        P.append(a + s[:, None] * (b - a))
        D.append(np.repeat(((b - a) / L)[None], k, 0))
        NN.append(np.repeat(nn[None], k, 0))
        W.append(np.full(k, L / k))                    # mm of CAD edge that the sample stands for
    return np.concatenate(P), np.concatenate(D), np.concatenate(NN), np.concatenate(W)


def sample_surface(T, area, N=None, rng=None):
    """Uniform random points on the mesh, about 1 per SURF_AREA mm^2 (z-buffer for occlusion,
    nearest-surface search for the stereo points). With N (triangle normals) also returns the
    normal of every sample."""
    rng = rng or np.random.default_rng(0)
    k = np.maximum(1, np.round(area / SURF_AREA).astype(int))
    idx = np.repeat(np.arange(len(T)), k)
    r = rng.random((len(idx), 2))
    flip = r.sum(1) > 1
    r[flip] = 1 - r[flip]
    A, B, C = T[idx, 0], T[idx, 1], T[idx, 2]
    S = A + r[:, :1] * (B - A) + r[:, 1:] * (C - A)
    return S if N is None else (S, N[idx])


def build_model(stl_path=STL_PATH):
    """Everything the pose pipeline needs, in the centred model frame."""
    T, N, area = read_stl(stl_path)
    lo, hi = T.reshape(-1, 3).min(0), T.reshape(-1, 3).max(0)
    centre = 0.5 * (lo + hi)
    planes = face_planes(T, N, area, lo, hi)
    seg, nrm = sharp_edges(T, N)
    ep, ed, en, ew = sample_edges(seg, nrm)
    Tc = T - centre
    surf, surf_nrm = sample_surface(Tc, area, N)
    model = dict(
        centre_stl=centre, size=hi - lo, half=(hi - lo) / 2,
        # plane k: outward unit normal m (model frame) and offset o, the plate is {x : m.x = o}
        faces=[dict(axis=ax, sign=s, name=FACE_NAMES[(ax, s)],
                    normal=np.eye(3)[ax] * s, offset=s * (planes[(ax, s)] - centre[ax]))
               for ax in range(3) for s in (1, -1)],
        edge_pts=ep - centre, edge_dir=ed, edge_nrm=en, edge_len=ew, edge_seg=seg - centre,
        surface=surf, surface_nrm=surf_nrm, tri=Tc, tri_nrm=N,
        dock_point=DOCK_STL - centre, dock_normal=DOCK_NORMAL, dock_size=DOCK_SIZE,
        n_triangles=len(T),
    )
    # feature edges: samples inside a face (holes, pocket, chip, ...), i.e. not on the box outline where
    # two coordinates are close to the outside. The outline fits every orientation hypothesis equally.
    near = np.abs(model["edge_pts"]) > model["half"] - FEATURE_MARGIN
    model["feature"] = near.sum(1) <= 1
    return model


def save_json(model, path=JSON_PATH):
    out = dict(
        source=os.path.relpath(STL_PATH, HERE), units="mm",
        frame="STL axes, origin at the bounding-box centre (centre_stl in STL coordinates)",
        centre_stl=model["centre_stl"].round(3).tolist(), size=model["size"].round(3).tolist(),
        faces=[dict(name=f["name"], normal=f["normal"].tolist(), offset=round(f["offset"], 3)) for f in model["faces"]],
        n_sharp_edges=int(len(model["edge_seg"])), n_edge_samples=int(len(model["edge_pts"])),
        n_surface_samples=int(len(model["surface"])),
        dock=dict(point=model["dock_point"].round(3).tolist(), normal=model["dock_normal"].tolist(),
                  pocket_size_mm=list(model["dock_size"])),
        edge_angle_deg=EDGE_ANGLE_DEG,
    )
    json.dump(out, open(path, "w"), indent=2)


def preview(model, path, scale=5):
    """Two orthographic views of the sharp edges (cv2 only draws), docking point in red."""
    import cv2
    S = model["edge_seg"]
    half = model["half"]
    tiles = []
    for (i, j), title in [((2, 1), "from -X (docking face): z right, y up"), ((0, 2), "from +Y (top): x right, z up")]:
        W, H = int(2 * half[i] * scale) + 40, int(2 * half[j] * scale) + 60
        img = np.full((H, W, 3), 255, np.uint8)
        to_px = lambda p: (int(round((p[i] + half[i]) * scale)) + 20, int(round((half[j] - p[j]) * scale)) + 40)
        for a, b in S:
            cv2.line(img, to_px(a), to_px(b), (0, 0, 0), 1, cv2.LINE_AA)
        if i == 2:
            cv2.drawMarker(img, to_px(model["dock_point"]), (0, 0, 255), cv2.MARKER_CROSS, 30, 3)
        cv2.putText(img, title, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 2)
        tiles.append(img)
    H = max(t.shape[0] for t in tiles)
    tiles = [np.pad(t, ((0, H - t.shape[0]), (0, 0), (0, 0)), constant_values=255) for t in tiles]
    cv2.imwrite(path, np.hstack(tiles))


if __name__ == "__main__":
    m = build_model()
    save_json(m)
    print(f"{m['n_triangles']} triangles, size {np.round(m['size'], 2)} mm, centre (STL) {np.round(m['centre_stl'], 2)}")
    for f in m["faces"]:
        print(f"  face {f['name']:16s} plate offset {f['offset']:7.2f} mm (half size {m['half'][f['axis']]:.2f})")
    print(f"  {len(m['edge_seg'])} sharp edges -> {len(m['edge_pts'])} samples, {len(m['surface'])} surface samples")
    print(f"  docking point {np.round(m['dock_point'], 2)} mm, normal {m['dock_normal']}")
    preview(m, os.path.join(HERE, "cubesat_model_preview.png"))
    print(f"saved {os.path.basename(JSON_PATH)} and cubesat_model_preview.png")
