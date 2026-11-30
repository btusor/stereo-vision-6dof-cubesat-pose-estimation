# Stereo-Vision 6-DoF Pose Estimation of a CubeSat

![Python](https://img.shields.io/badge/Python-NumPy%20%7C%20OpenCV-3776AB?logo=python&logoColor=white)
![Sensor](https://img.shields.io/badge/Sensor-Intel%20RealSense%20IR%20stereo-555555)

Course project for **Image Analysis with Microcomputer** at the Technical University of Denmark (DTU), fall 2026.

The goal is autonomous docking: from a single infrared stereo image pair, estimate the full **6-DoF pose of a DTU CubeSat** and the **docking frame** on its side (docking point, outward normal, range and approach angle). The core of the pipeline is written from scratch in NumPy, including corner detection, stereo matching, RANSAC plane fitting and the CAD-edge alignment.

<p align="center">
  <img src="media/overlay_stereo.png" width="820" alt="Left and right IR images with the fitted CAD edges and the docking normal">
</p>

## Pipeline

1. **Stereo points:** Shi–Tomasi corners in the left image, ZNCC matching along the rectified rows with a left/right check, triangulation.
2. **Object isolation:** DBSCAN keeps the 3D points that belong to the satellite.
3. **Plate fitting:** sequential RANSAC finds the 2–3 visible, mutually perpendicular side plates.
4. **Orientation hypotheses:** the plates give 24 candidate orientations (signed axis permutations), each with its own translation.
5. **Edge alignment and scoring:** the feature edges of the CAD model (mesh edges with a dihedral angle > 35°) are aligned to the image edges with a short Gauss–Newton fit on a distance transform. Each hypothesis gets the score *precision × recall*, and the highest score wins.
6. **Docking frame:** docking point, normal, range and approach angle from the final pose.

Full diagram: [`media/pipeline.png`](media/pipeline.png)

| Image edges | CAD feature edges | Aligned result |
|:---:|:---:|:---:|
| <img src="media/image_edges.png" width="260"> | <img src="media/cad_edges.png" width="260"> | <img src="media/aligned.png" width="260"> |

<p align="center">
  <img src="media/docking.png" width="360" alt="Docking pocket and outward normal on the CubeSat">
</p>

## Results

* On all **27 verified stereo pairs**, the correct orientation got the highest score, with a margin of 1.07–1.38 (median 1.20) over the best wrong hypothesis.
* About 12 s per pair when three plates are visible, about 41 s with two.

<p align="center">
  <img src="media/scores_all_pairs.png" width="700" alt="Score of the correct orientation versus the best wrong orientation for every test pair">
</p>

## Repository structure

| Folder | Contents |
|---|---|
| [`CubeSat/`](CubeSat) | Pose pipeline (`cubesat_simple.py` is the main entry point), camera parameters, the captured stereo pairs and figure scripts. |
| [`Models/`](Models) | CAD of the satellite; `DTU_CubeSat.STL` is the model used by the pipeline. |
| [`Calibration/`](Calibration) | Checkerboard calibration of the RealSense cameras. |
| [`Recording/`](Recording) | Capture scripts for the IR stereo pairs. |
| [`media/`](media) | Images used in this README. |

## Usage

```bash
cd CubeSat
python cubesat_simple.py              # every pair in captures/ -> results_simple/
python cubesat_simple.py --pair 066   # one pair only
```
