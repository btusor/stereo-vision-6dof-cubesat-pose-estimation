"This script shows the left and right infrared streams and the RGB stream from a RealSense camera in separate windows. The IR dot pattern projector is turned off to avoid interference with the infrared images. If the frames drop on a USB 2 cable, lower the resolution/fps below."

import pyrealsense2 as rs
import numpy as np
import cv2

# 1280x720 needs a USB 3 port and cable; on USB 2 use 640x480 (or lower)
WIDTH, HEIGHT, FPS = 640, 480, 30
RGB_WIDTH, RGB_HEIGHT = 640, 480

pipe = rs.pipeline()
cfg = rs.config()
cfg.enable_stream(rs.stream.infrared, 1, WIDTH, HEIGHT, rs.format.y8, FPS)
cfg.enable_stream(rs.stream.infrared, 2, WIDTH, HEIGHT, rs.format.y8, FPS)
cfg.enable_stream(rs.stream.color, RGB_WIDTH, RGB_HEIGHT, rs.format.bgr8, FPS)
profile = pipe.start(cfg)

# Turn off the IR dot pattern projector
depth_sensor = profile.get_device().first_depth_sensor()
depth_sensor.set_option(rs.option.emitter_enabled, 0)

try:
    while True:
        frames = pipe.wait_for_frames()
        left = np.asanyarray(frames.get_infrared_frame(1).get_data())
        right = np.asanyarray(frames.get_infrared_frame(2).get_data())
        rgb = np.asanyarray(frames.get_color_frame().get_data())

        cv2.imshow("Left IR", left)
        cv2.imshow("Right IR", right)
        cv2.imshow("RGB", rgb)
        if cv2.waitKey(1) & 0xFF == ord("q"):
            break
finally:
    pipe.stop()
    cv2.destroyAllWindows()
