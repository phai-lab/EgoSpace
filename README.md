<h2 align="center"> <a href="#">EgoSpace: Egocentric World Modeling with Geometry-Aligned Actions and Physics-Based Verification</a></h2>

<p align="center">
  Anonymous Authors
</p>

<h5 align="center">

[![arXiv](https://img.shields.io/badge/Arxiv-Coming_Soon-b31b1b.svg?logo=arXiv)](#)
[![Home Page](https://img.shields.io/badge/Project-Website-green.svg)](https://egospace-wm.github.io/)

</h5>

<p align="center">
  <a href="https://egospace-wm.github.io/">
    <img src="page/assets/images/teaser_v7.webp" width="100%" alt="EgoSpace: head motion, hand motion and scene geometry placed in one metric 3D space before generation, then verified physically">
  </a>
</p>

<div align="center">
This repository is the official implementation of EgoSpace.
EgoSpace places head motion, hand motion, and scene geometry in one metric 3D space before generation, then checks whether the generated interaction is physically plausible.
</div>
<br>

## Table of Contents

- [Table of Contents](#table-of-contents)
- [Updates](#updates)
- [Overview](#overview)
  - [Pipeline](#pipeline)
  - [Repository Structure](#repository-structure)
- [Get Started](#get-started)
  - [Installation](#installation)
  - [Checkpoints](#checkpoints)
  - [Example Data](#example-data)
  - [Preprocessing](#preprocessing)
  - [Inference](#inference)
  - [Counterfactual Actions](#counterfactual-actions)
- [Acknowledgement](#acknowledgement)
- [Citation](#citation)
- [License](#license)

## Updates

**[2026-12]** Released the preprocessing pipeline, inference code and the example clips of the project page.

## Overview

Egocentric world models generate first-person interactions from head and hand actions, but when the generator has to place each hand relative to the scene on its own, the generated interaction can drift from the commanded action even though the video looks convincing. Given the initial frame, the commanded actions already determine where each hand lies relative to the observed geometry, so EgoSpace computes this placement **before** generation:

- **Geometry-aligned actions.** Head motion, hand motion (MANO) and the initial-frame scene (Depth Pro point cloud) are placed in one metric 3D space anchored at the initial camera and rendered together, with one shared z-buffer, into a single **action video**. A trainable action branch injects this video into a frozen **Wan 2.1** I2V backbone.
- **Physics-based verification.** Counterfactual hand edits test whether objects respond to the commanded action, and dexterous execution in simulation tests whether a physical hand could reproduce the generated interaction.

### Pipeline

```
first frame ─► Depth Pro ─► point cloud ─┐
camera trajectory ───────────────────────┼─► joint render (one z-buffer) ─► action video + mask ─► EgoSpace (Wan 2.1 + action branch) ─► video
hand MANO tracks ─► MANO meshes ─────────┘                                                         ▲
                                                               prompt + 3 object views ────────────┘
```

### Repository Structure

```
.
├── src/
│   ├── egospace/            # preprocessing pipeline and inference wrapper
│   │   ├── io.py            #   camera.npz / mano.npz formats, video I/O
│   │   ├── mano.py          #   MANO forward (smplx)
│   │   ├── scene_render.py  #   Depth Pro depth, first-frame point cloud
│   │   ├── render.py        #   joint renderer: point cloud + MANO meshes in one z-buffer
│   │   ├── hand_seg.py      #   SAM 3 first-frame hand mask (optional)
│   │   ├── preprocess.py    #   full preprocessing
│   │   └── inference.py     #   generation call
│   ├── scr/                 # model code (encoders, trainer, Depth Pro, inference in scr/inference/infer.py)
│   └── wan/                 # vendored Wan2.1 package (Apache-2.0, see src/wan/LICENSE.txt)
├── examples/
│   ├── preprocess.py        # CLI: first frame + camera + MANO → control.mp4 + control_mask.mp4
│   └── inference.py         # CLI: first frame + control video/mask + camera + 3 object views + prompt → video
├── data/                    # the two Counterfactual Action Following clips of the project page
├── page/                    # project page source
└── checkpoints/             # weights (not in git, see below)
```

## Get Started

### Installation
1. **Download repo:**
   ```bash
   git clone https://github.com/phai-lab/EgoSpace.git
   cd EgoSpace
   ```

2. **Create and activate conda environment:**
   ```bash
   conda create -n egospace python=3.12 -y
   conda activate egospace
   ```

3. **Install Python dependencies** (tested with torch 2.8.0 + CUDA 12.8):
   ```bash
   pip install -r requirements.txt

   # optional: SAM 3 hand masks when no --hand-mask is given
   pip install git+https://github.com/facebookresearch/sam3
   ```

### Checkpoints
Weights go in `checkpoints/` (the CLIs default to these paths):

| path | source |
|---|---|
| `checkpoints/egospace/final.pt` | EgoSpace checkpoint (`resolved_config.yaml` next to it) |
| `checkpoints/Wan2.1-I2V-14B-720P/` | [Wan-AI/Wan2.1-I2V-14B-720P](https://huggingface.co/Wan-AI/Wan2.1-I2V-14B-720P) |
| `checkpoints/depth_pro.pt` | [apple/DepthPro](https://huggingface.co/apple/DepthPro) |
| `checkpoints/mano/MANO_{LEFT,RIGHT}.pkl` | [MANO](https://mano.is.tue.mpg.de) (licence required) |
| `checkpoints/sam3.pt` | [facebook/sam3](https://huggingface.co/facebook/sam3), only without `--hand-mask` |

### Example Data
`data/` holds the two HOT3D clips used for Counterfactual Action Following on the project page:

| folder | edit | object |
|---|---|---|
| `withdraw_clip-001995/` | hands stop 5 cm before the flask (never touch it) → the flask must stay still | flask |
| `reroute_clip-002054/` | right hand grasps, then is redirected 15 cm → the bottle must follow | mustard bottle |

Each folder contains the first frame, camera trajectory, edited and original MANO tracks, hand mask, the paper's control video and mask, three object views, the prompt, and the paper / real videos. File formats: [`data/README.md`](data/README.md).

### Preprocessing
Inputs: the initial RGB frame, the camera trajectory (`camera.npz`: `K`, `world_to_camera` [N,4,4], OpenCV axes) and the hand MANO tracks in the same world frame (`mano.npz`: per hand `hand_pose` [N,15 PCA or 45], `wrist` [N,6] = global orient + translation, `betas`). Formats in [`src/egospace/io.py`](src/egospace/io.py).

```bash
python examples/preprocess.py \
    --first-frame data/withdraw_clip-001995/first_frame.png \
    --camera      data/withdraw_clip-001995/camera.npz \
    --mano        data/withdraw_clip-001995/mano.npz \
    --hand-mask   data/withdraw_clip-001995/hand_mask.png \
    --output-dir  outputs/withdraw_clip-001995
```

Steps:
1. The first-frame hand pixels (`--hand-mask`, or SAM 3 instances that the frame-0 MANO hands fall on) are removed.
2. Depth Pro (with the known focal length; or `--depth`) lifts the rest into a coloured point cloud.
3. For each of the N cameras, the point cloud and the MANO meshes are rendered together with one shared z-buffer (hands occlude the scene and are occluded by it; hands use the training shading, in grayscale).

Outputs: `control.mp4`, `control_mask.mp4` (white = generate: disocclusions and visible hands; black = known scene; uncovered pixels gray 127), plus `depth.npy`, `hand_mask.png`. Renders are capped at `--max-size` px (default 640; HOT3D training controls were 608×608). About 1.5 min per 81-frame clip (Depth Pro on GPU, rendering on CPU).

### Inference

```bash
python examples/inference.py \
    --first-frame   data/withdraw_clip-001995/first_frame.png \
    --control-video data/withdraw_clip-001995/control.mp4 \
    --control-mask  data/withdraw_clip-001995/control_mask.mp4 \
    --camera        data/withdraw_clip-001995/camera.npz \
    --object-images data/withdraw_clip-001995/object_views/view_{1,2,3}.png \
    --prompt        "$(cat data/withdraw_clip-001995/prompt.txt)" \
    --output        outputs/withdraw_clip-001995/egospace.mp4
```

Use `outputs/<clip>/control.mp4` / `control_mask.mp4` / `camera.npz` from preprocessing in the same way. The object views are three renders/crops of the manipulated object on a gray background.

- **Output:** 81 frames, 480×480, 16 fps.
- **Defaults:** seed 23, 40 steps, guidance 5, shift 3 (paper settings).
- **Hardware:** one GPU with ~65 GB, about 8 min per clip.

### Counterfactual Actions
Edit the MANO tracks (e.g. `data/*/mano_original.npz` → `mano.npz`), then rerun preprocessing and inference.

## Acknowledgement

This work is built on many amazing research works and open-source projects, thanks a lot to all the authors for sharing!

- [Wan 2.1](https://github.com/Wan-Video/Wan2.1)
- [Depth Pro](https://github.com/apple/ml-depth-pro) and [SAM 3](https://github.com/facebookresearch/sam3)
- [MANO](https://mano.is.tue.mpg.de) and [smplx](https://github.com/vchoutas/smplx)
- The [HOT3D](https://facebookresearch.github.io/hot3d/) and [H2O](https://taeinkwon.com/projects/h2o/) datasets

## Citation
If you find our work useful in your research, please consider giving a star :star: and citing the following paper :pencil:.

```bibtex
@misc{egospace2026,
      title={EgoSpace: Egocentric World Modeling with Geometry-Aligned Actions and Physics-Based Verification},
      author={Anonymous Authors},
      year={2026},
}
```

## License

`src/wan/` is a vendored copy of [Wan2.1](https://github.com/Wan-Video/Wan2.1) and remains under its original Apache-2.0 license ([`src/wan/LICENSE.txt`](src/wan/LICENSE.txt)). MANO, Depth Pro and SAM 3 weights are subject to their own licenses.
