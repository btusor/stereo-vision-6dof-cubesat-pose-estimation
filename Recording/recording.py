"""Record IR stereo samples with the D455.

Shows the left and right IR camera in two windows.
    s        save left_001.png / right_001.png, left_002.png ...
    + / -    exposure up / down (x1.4)
    g / h    gain up / down (step 16)
    a        toggle auto exposure
    q / Esc  quit

The sample/ folder is created next to this script. Numbering continues after the
highest existing number, so restarting the script never overwrites old samples.
"""

import glob
import os
import re
import cv2
import numpy as np
import pyrealsense2 as rs

width, height, FPS = 1280, 800, 15      # native IR resolution (720 is a crop)
EXPOSURE_US, GAIN = 16000.0, 30.0       # start values, gain 16 = minimum (least noise)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "sample")


def next_index(folder):
    nums = [int(m.group(1)) for f in glob.glob(os.path.join(folder, "left_*.png"))
            if (m := re.search(r"left_(\d+)\.png$", f))]
    return max(nums, default=0) + 1


def main():
    os.makedirs(OUT, exist_ok=True)
    idx = next_index(OUT)

    pipeline, config = rs.pipeline(), rs.config()
    config.enable_stream(rs.stream.infrared, 1, width, height, rs.format.y8, FPS)   # left
    config.enable_stream(rs.stream.infrared, 2, width, height, rs.format.y8, FPS)   # right
    profile = pipeline.start(config)
    sensor = profile.get_device().first_depth_sensor()
    if sensor.supports(rs.option.emitter_enabled):
        sensor.set_option(rs.option.emitter_enabled, 0)                    # no dot pattern

    exp, gain, auto = EXPOSURE_US, GAIN, False
    max_exp = 1e6 / FPS - 500                                              # must fit in one frame
    sensor.set_option(rs.option.enable_auto_exposure, 0)
    sensor.set_option(rs.option.exposure, exp)
    sensor.set_option(rs.option.gain, gain)

    print(f"Saving to {OUT}, next index {idx:03d}.")
    print("s = save, +/- = exposure, g/h = gain, a = auto exposure, q / Esc = quit")
    cv2.namedWindow("IR left", cv2.WINDOW_NORMAL)
    cv2.namedWindow("IR right", cv2.WINDOW_NORMAL)

    try:
        while True:
            frames = pipeline.wait_for_frames()
            f1, f2 = frames.get_infrared_frame(1), frames.get_infrared_frame(2)
            if not (f1 and f2):
                continue
            left = np.asanyarray(f1.get_data()).copy()
            right = np.asanyarray(f2.get_data()).copy()

            # show saturated pixels in red so over-exposure is visible
            view = cv2.cvtColor(left, cv2.COLOR_GRAY2BGR)
            view[left >= 250] = (0, 0, 255)
            txt = "auto" if auto else f"exp {exp:.0f} us  gain {gain:.0f}"
            cv2.putText(view, txt, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 255, 0), 2)
            cv2.imshow("IR left", view)
            cv2.imshow("IR right", right)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("+"), ord("="), ord("-")) and not auto:
                exp *= 1.4 if key != ord("-") else 1 / 1.4
                exp = float(np.clip(exp, 1, max_exp))
                sensor.set_option(rs.option.exposure, exp)
            if key in (ord("g"), ord("h")) and not auto:
                gain = float(np.clip(gain + (16 if key == ord("g") else -16), 16, 248))
                sensor.set_option(rs.option.gain, gain)
            if key == ord("a"):
                auto = not auto
                sensor.set_option(rs.option.enable_auto_exposure, 1 if auto else 0)
                if not auto:
                    sensor.set_option(rs.option.exposure, exp)
                    sensor.set_option(rs.option.gain, gain)
            if key == ord("s"):
                cv2.imwrite(os.path.join(OUT, f"left_{idx:03d}.png"), left)
                cv2.imwrite(os.path.join(OUT, f"right_{idx:03d}.png"), right)
                print(f"saved left_{idx:03d}.png, right_{idx:03d}.png  ({txt})")
                idx += 1
    finally:
        pipeline.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()