"""Live plot of the Intel RealSense D455 IMU (accelerometer + gyroscope).

Usage:
    python IMU_test.py                     # accel 200 Hz, gyro 200 Hz, 10 s window
    python IMU_test.py --accel-fps 400 --gyro-fps 400 --window 5
    python IMU_test.py --csv imu_log.csv   # also log every sample

Accel is in m/s^2 (camera axes, gravity shows up as ~9.81 on one axis),
gyro is in rad/s. Close the plot window or press Ctrl+C to quit.
"""
import argparse
import collections
import csv
import threading

import matplotlib.pyplot as plt
import pyrealsense2 as rs
from matplotlib.animation import FuncAnimation


class ImuBuffer:
    """Thread-safe rolling buffer filled from the librealsense callback thread."""

    def __init__(self, maxlen, csv_path=None):
        self.lock = threading.Lock()
        self.data = {name: collections.deque(maxlen=maxlen) for name in ("accel", "gyro")}
        self.t0 = None
        self.csv_file = open(csv_path, "w", newline="") if csv_path else None
        if self.csv_file:
            self.writer = csv.writer(self.csv_file)
            self.writer.writerow(["sensor", "t_s", "x", "y", "z"])

    def add(self, name, t_ms, x, y, z):
        with self.lock:
            if self.t0 is None:
                self.t0 = t_ms
            t = (t_ms - self.t0) / 1000.0
            self.data[name].append((t, x, y, z))
            if self.csv_file:
                self.writer.writerow([name, f"{t:.6f}", x, y, z])

    def snapshot(self, name):
        with self.lock:
            return list(self.data[name])

    def close(self):
        if self.csv_file:
            self.csv_file.close()


def main():
    ap = argparse.ArgumentParser(description="Live plot of the RealSense D455 IMU")
    ap.add_argument("--accel-fps", type=int, default=200, choices=[100, 200, 400],
                    help="accelerometer rate in Hz (supported rates depend on the D455 firmware)")
    ap.add_argument("--gyro-fps", type=int, default=200, choices=[200, 400],
                    help="gyroscope rate in Hz")
    ap.add_argument("--window", type=float, default=10.0, help="seconds shown on screen")
    ap.add_argument("--csv", help="optional CSV file to log every sample")
    args = ap.parse_args()

    buf = ImuBuffer(maxlen=int(args.window * 850), csv_path=args.csv)

    def on_frame(frame):
        # Called from librealsense's own thread for every IMU sample.
        frames = frame.as_frameset() if frame.is_frameset() else [frame]
        for f in frames:
            if not f.is_motion_frame():
                continue
            st = f.get_profile().stream_type()
            name = "accel" if st == rs.stream.accel else "gyro" if st == rs.stream.gyro else None
            if name:
                v = f.as_motion_frame().get_motion_data()
                buf.add(name, f.get_timestamp(), v.x, v.y, v.z)

    pipeline = rs.pipeline()
    config = rs.config()
    config.enable_stream(rs.stream.accel, rs.format.motion_xyz32f, args.accel_fps)
    config.enable_stream(rs.stream.gyro, rs.format.motion_xyz32f, args.gyro_fps)
    pipeline.start(config, on_frame)

    fig, (ax_a, ax_g) = plt.subplots(2, 1, sharex=True, figsize=(10, 6))
    fig.suptitle("RealSense D455 IMU")
    colors = {"x": "tab:red", "y": "tab:green", "z": "tab:blue"}
    lines = {}
    for ax, name, unit in ((ax_a, "accel", "m/s²"), (ax_g, "gyro", "rad/s")):
        for i, axis in enumerate("xyz"):
            (lines[name, i],) = ax.plot([], [], color=colors[axis], lw=1, label=axis)
        ax.set_ylabel(f"{name} [{unit}]")
        ax.grid(True, alpha=0.3)
        ax.legend(loc="upper left", ncol=3)
    ax_g.set_xlabel("time [s]")
    readout = ax_a.text(0.99, 0.95, "", transform=ax_a.transAxes, ha="right", va="top",
                        family="monospace", fontsize=9)

    def update(_):
        t_max = 0.0
        for ax, name in ((ax_a, "accel"), (ax_g, "gyro")):
            samples = buf.snapshot(name)
            if not samples:
                continue
            t, x, y, z = zip(*samples)
            for i, series in enumerate((x, y, z)):
                lines[name, i].set_data(t, series)
            t_max = max(t_max, t[-1])
            ax.relim()
            ax.autoscale_view(scalex=False)
            if name == "accel":
                readout.set_text(f"a = ({x[-1]:+6.2f}, {y[-1]:+6.2f}, {z[-1]:+6.2f})")
        ax_a.set_xlim(max(0.0, t_max - args.window), max(args.window, t_max))
        return list(lines.values()) + [readout]

    anim = FuncAnimation(fig, update, interval=33, cache_frame_data=False)  # ~30 fps redraw
    try:
        plt.show()
    except KeyboardInterrupt:
        pass
    finally:
        pipeline.stop()
        buf.close()
    del anim


if __name__ == "__main__":
    main()
