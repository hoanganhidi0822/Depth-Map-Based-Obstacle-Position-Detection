<div align="center">

# Depth-Map-Based Obstacle Positioning

### Locating road obstacles in 3D with a single calibrated camera

**Phan Van Hoang Anh**<br><sub>Intelligent Systems Laboratory (ISLab), HCMUTE</sub>

<p>
<img src="https://img.shields.io/badge/PyTorch-deep%20learning-EE4C2C?style=flat-square&logo=pytorch&logoColor=white" alt="PyTorch: deep learning">
<img src="https://img.shields.io/badge/OpenCV-vision-5C3EE8?style=flat-square&logo=opencv&logoColor=white" alt="OpenCV: vision">
<img src="https://img.shields.io/badge/Depth-MiDaS%20DPT-6A3D9A?style=flat-square" alt="Depth: MiDaS DPT">
<img src="https://img.shields.io/badge/Segmentation-PIDNet--S-1F78B4?style=flat-square" alt="Segmentation: PIDNet-S">
</p>

</div>

---

## TL;DR

Can one ordinary camera tell a vehicle *where* an obstacle is, not only that it exists? This prototype segments the road scene, estimates dense depth, and combines both with the camera geometry to compute the ground position of each obstacle. The idea was developed further in [RTK-GPS-BASED-AUTONOMOUS-DRIVING](https://github.com/hoanganhidi0822/RTK-GPS-BASED-AUTONOMOUS-DRIVING), with YOLO11 and Depth Anything V2.

## Method

```mermaid
flowchart LR
  I[Camera frame] --> U[Undistort]
  U --> S[PIDNet-S<br/>4 classes]
  U --> D[MiDaS<br/>DPT-Large 384]
  S --> B[Obstacle boxes]
  B --> M[Median depth<br/>per box]
  D --> M
  M --> P[Back-projection]
  P --> G[Camera tilt and height<br/>to ground frame]
```

1. **Segment.** PIDNet-S labels each pixel as background, road, person or car, and contours give the obstacle boxes.
2. **Estimate depth.** MiDaS DPT-Large predicts relative depth. The map is normalized, inverted, and scaled by an empirical factor.
3. **Back-project.** With median box depth $Z$ and box center $(u, v)$:

```math
X = \frac{(u - c_x)\,Z}{f_x}, \qquad Y = \frac{(v - c_y)\,Z}{f_y}
```

4. **Move to the ground frame** using the camera height (2.0 m) and downward tilt (25°).

## Quick start

```bash
git clone https://github.com/hoanganhidi0822/Depth-Map-Based-Obstacle-Position-Detection.git
cd Depth-Map-Based-Obstacle-Position-Detection/Road-Segmentation
pip install torch torchvision opencv-python numpy pillow timm
python main_depth.py
```

Place the PIDNet checkpoint at `Road-Segmentation/weights/model_PID_s_3_class.pt` and the `dpt_large_384` checkpoint where the [MiDaS](https://github.com/isl-org/MiDaS) loader expects it. The checkpoints are not included. The script reads camera `0`.

**Use your own camera.** Run `calibration_camera/calibration.py` on checkerboard images, then update the files in `camera_param/` and the intrinsics, height, tilt and scale factor in `main_depth.py`.

## Repository structure

| Path | Purpose |
|---|---|
| `Road-Segmentation/main_depth.py` | Full pipeline: segmentation, depth and position |
| `Road-Segmentation/main.py` | Segmentation only |
| `Road-Segmentation/models/` | PIDNet |
| `calibration_camera/` | Checkerboard calibration |
| `MiDaS-master/` | MiDaS source |

## Limitations

- MiDaS depth is relative and is normalized per frame, so the metric scale can drift with scene content.
- In the [follow-up study](https://arxiv.org/abs/2507.12449), MiDaS had a distance error of 0.10 m at 3 m but 5.35 m at 15 m. Depth Anything V2 stayed at 0.37 m at 15 m, so it replaced MiDaS.
- The ground transform assumes a flat road and a fixed camera pose.

## Citation

The follow-up work is described in [this paper](https://arxiv.org/abs/2507.12449):

```bibtex
@inproceedings{phan2025vision,
  title     = {Vision-based perception for autonomous vehicles in obstacle avoidance scenarios},
  author    = {Phan, Van-Hoang-Anh and Nguyen, Chi-Tam and Au, Doan-Trung and
               Phan, Thanh-Danh and Duong, Minh-Thien and Le, My-Ha},
  booktitle = {IEEE International Conference on Human System Interaction (HSI)},
  year      = {2025},
  eprint    = {2507.12449},
  archivePrefix = {arXiv},
  primaryClass  = {cs.CV}
}
```

## Acknowledgements

Built on [MiDaS](https://github.com/isl-org/MiDaS) (Ranftl et al.) and [PIDNet](https://github.com/XuJiacong/PIDNet) (Xu et al., CVPR 2023).

---

<div align="center"><sub>Maintained by <a href="https://github.com/hoanganhidi0822">Phan Van Hoang Anh</a> · Questions and bug reports are welcome in Issues.</sub></div>
