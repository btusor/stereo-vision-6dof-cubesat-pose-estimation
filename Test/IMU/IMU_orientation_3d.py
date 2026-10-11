import argparse
import threading
import matplotlib.pyplot as plt
import numpy as np
import pyrealsense2 as rs
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

G = 9.81
UP = np.array([0.0, 0.0, 1.0])

# Hamilton product ebtween two quaternions
def q_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return np.array([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ])


def q_to_matrix(q):
    """Rotation matrix R (camera frame -> display frame)."""
    w, x, y, z = q
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])


def q_from_up(a):
    """Quaternion that rotates the measured 'up' direction a (camera frame) onto +z."""
    a = a / np.linalg.norm(a)
    d = float(np.dot(a, UP))
    if d < -0.999999:  # upside down: rotate 180 degrees about x
        return np.array([0.0, 1.0, 0.0, 0.0])
    q = np.array([1.0 + d, *np.cross(a, UP)])
    return q / np.linalg.norm(q)


class Orientation:
    """Mahony complementary filter, fed from the librealsense callback thread."""

    CALIB_S = 1.0

    def __init__(self, kp):
        self.kp = kp
        self.lock = threading.Lock()
        self.q = np.array([1.0, 0.0, 0.0, 0.0])
        self.accel = None
        self.bias = np.zeros(3)
        self.reset_requested = False
        self._restart_calibration()

    def _restart_calibration(self):
        self.calibrating = True
        self.calib_start = None
        self.calib_sum = np.zeros(3)
        self.calib_n = 0
        self.last_t = None

    def on_accel(self, v):
        with self.lock:
            self.accel = np.array(v)

    def on_gyro(self, t_ms, v):
        t = t_ms / 1000.0
        w = np.array(v)
        with self.lock:
            if self.calibrating:
                if self.calib_start is None:
                    self.calib_start = t
                self.calib_sum += w
                self.calib_n += 1
                if t - self.calib_start >= self.CALIB_S and self.accel is not None:
                    self.bias = self.calib_sum / self.calib_n
                    self.q = q_from_up(self.accel)
                    self.calibrating = False
                    self.last_t = t
                return

            if self.reset_requested and self.accel is not None:
                self.q = q_from_up(self.accel)
                self.reset_requested = False
                self.last_t = t
                return

            dt = t - self.last_t if self.last_t is not None else 0.0
            self.last_t = t
            if dt <= 0.0 or dt > 0.1:
                return

            w = w - self.bias
            a = self.accel
            # Only correct with the accelerometer when it is close to pure gravity.
            if a is not None and abs(np.linalg.norm(a) - G) < 2.0:
                up_meas = a / np.linalg.norm(a)
                up_est = q_to_matrix(self.q)[2]  # display "up" seen from the camera frame
                w = w + self.kp * np.cross(up_meas, up_est)

            self.q = self.q + 0.5 * dt * q_mul(self.q, np.array([0.0, *w]))
            self.q /= np.linalg.norm(self.q)

    def snapshot(self):
        with self.lock:
            return self.q.copy(), self.calibrating


# D455 body half-sizes in metres (124 x 29 x 26 mm), scaled up 8x for display.
HALF = np.array([0.062, 0.0145, 0.013]) * 8
# Camera frame: x right, y down, z forward. Corner index bits: x, y, z.
CORNERS = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)]) * HALF
FACES = [
    [0, 1, 3, 2], [4, 5, 7, 6],  # x = -/+
    [0, 1, 5, 4], [2, 3, 7, 6],  # y = -/+
    [0, 2, 6, 4], [1, 3, 7, 5],  # z = -/+  (last one is the lens side, z = +)
]
FRONT_FACE = 5


def main():
    ap = argparse.ArgumentParser(description="Live 3D orientation of the RealSense D455 IMU")
    ap.add_argument("--accel-fps", type=int, default=200, choices=[100, 200, 400])
    ap.add_argument("--gyro-fps", type=int, default=200, choices=[200, 400])
    ap.add_argument("--kp", type=float, default=1.0,
                    help="accelerometer correction gain (higher = faster drift correction, noisier)")
    args = ap.parse_args()

    ori = Orientation(args.kp)

    def on_frame(frame):
        frames = frame.as_frameset() if frame.is_frameset() else [frame]
        for f in frames:
            if not f.is_motion_frame():
                continue
            st = f.get_profile().stream_type()
            v = f.as_motion_frame().get_motion_data()
            if st == rs.stream.accel:
                ori.on_accel((v.x, v.y, v.z))
            elif st == rs.stream.gyro:
                ori.on_gyro(f.get_timestamp(), (v.x, v.y, v.z))

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, args.accel_fps)
    config.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, args.gyro_fps)
    pipeline.start(config, on_frame)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    lim = 1.2
    ax.set(xlim=(-lim, lim), ylim=(-lim, lim), zlim=(-lim, lim),
           xlabel="X", ylabel="Y", zlabel="Z (up)")
    ax.set_box_aspect((1, 1, 1))
    ax.computed_zorder = False  # honour zorder: the vector is drawn over the translucent box
    ax.view_init(elev=22, azim=-60)

    face_colors = ["#9ecae1"] * 6
    face_colors[FRONT_FACE] = "#fdae6b"
    box = Poly3DCollection([CORNERS[f] for f in FACES], facecolors=face_colors,
                           edgecolors="k", linewidths=1, alpha=0.3, zorder=1)
    ax.add_collection3d(box)
    (vec,) = ax.plot([0, 0], [0, 0], [0, 0], color="red", lw=4, zorder=10)
    (exit_pt,) = ax.plot([0], [0], [0], "o", color="darkred", ms=8, zorder=11)  # where it leaves the box
    (origin_pt,) = ax.plot([0], [0], [0], "o", color="black", ms=4, zorder=11)  # box centre
    status = fig.text(0.5, 0.95, "", ha="center", va="top", fontsize=11)

    def on_key(event):
        if event.key == "r":
            with ori.lock:
                ori.reset_requested = True

    fig.canvas.mpl_connect("key_press_event", on_key)

    vec_len = 1.1

    def update(_):
        q, calibrating = ori.snapshot()
        if calibrating:
            status.set_text("Calibrating gyro - keep the camera still...")
        else:
            status.set_text("Red vector = lens direction (leaves through the orange face)   |   'r' = reset")
        R = q_to_matrix(q)
        box.set_verts([(CORNERS[f] @ R.T) for f in FACES])
        tip = R @ np.array([0.0, 0.0, vec_len])
        vec.set_data_3d([0, tip[0]], [0, tip[1]], [0, tip[2]])
        face = R @ np.array([0.0, 0.0, HALF[2]])  # centre of the lens-side face
        exit_pt.set_data_3d([face[0]], [face[1]], [face[2]])
        return box, vec, exit_pt, status

    anim = FuncAnimation(fig, update, interval=33, cache_frame_data=False)
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
    del anim


if __name__ == "__main__":
    main()
