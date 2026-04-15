## DuoMo
Official implementation for the paper (under submission): \
**DuoMo: Dual Motion Diffusion for World-space Human Reconstruction**  
[Yufu Wang](), [Evonne Ng](), [Soyong Shin](), [Rawal Khirodkar](), [Yuan Dong](), [Zhaoen Su](), [Jinhyung Park]()\
[Kris Kitani](), [Alexander Richard](), [Fabian Prada](), [Michael Zollhoefer]()\
[[Project Page]()]
[[Arxiv]()]

<img src="data/teaser.jpg" width="700">


## Installation
1. Clone the repository.
```Bash
git clone https://github.com/facebookresearch/duomo.git
cd duomo
```
2. Setup Python environment.
```Bash
conda create -n duomo python=3.12
conda activate duomo
pip install -r requirements.txt
```
3. Install third-party dependencies This pulls external repositories (e.g., PromptHMR) into `third_party/`.
```Bash
bash scripts/install_third_party.sh
```


## Prepare data
Run the following commands to download all checkpoints and processed dataset features into `data/`. The second command will prompt you to register and log in to access SMPL.
```Bash
# Checkpoints and annotations
bash scripts/download_data.sh

# SMPLX family models
bash scripts/download_smplx.sh
```


## Demos
```bash
# By default it assumes static camera
python scripts/inference.py --video_path data/dance.mp4

# Example command with camera motion
python scripts/inference.py --video_path data/your_video.mp4 --camera_poses your_slam_results.npy
```
**Note on Camera Motion**: By default, the demo assumes a static camera setup. While this release does not include an integrated SLAM module, the pipeline fully supports moving cameras. If you have pre-computed camera motion (e.g., from SLAM or device sensors), you can provide them as input.

**Output Coordinates**: When camera extrinsics are provided, the final reconstructed motion will be aligned to the coordinate system of the first video frame (first camera pose as world origin). Camera extrinsics should be provided as a .npy file containing a (N, 4, 4) array (Rotation and Translation matrix per frame).

## Evaluation
We provide pre-computed features (dense lod6 keypoints, image features, etc) for evaluation. 
*Note: These files do not contain the original images/videos. You must obtain the raw data from the official [EMDB](website-link), [RICH](website-link), and [EgoBody](website-link) websites.*
```bash
# Available datasets: EMDB, RICH, EgoBody
python scripts/evaluation.py --dataset emdb2
```

## Training
```bash
# Training the camera-space motion diffusion model
sbatch scripts/train_stage1.sh

# Training the world-space motion diffusion model
sbatch scripts/train_stage2.sh
```

## Project structure
```text
DuoMo/
├── src/
│   ├── data/            # <-- dataset loading
│   ├── models/          # <-- architecture
│   ├── processors/      # <-- wrapper for third-party processes
│   ├── recipes/         # <-- configurations
│   ├── trainer/         # <-- training
│   ├── utils/
│   ├── vis/
│   ├── __init__.py  
│   ├── inference.py      # <-- pipeline
│   └── evaluation.py     # <-- evaluation
│ 
├── third_party/          (after installation)
│   ├── GVHMR/            # <-- for synthetic camera motion on AMASS
│   └── PromptHMR/        # <-- for image feature encoding
│ 
├── scripts/              # <-- demo, training and evlauation scripts
├── data/                 # <-- hold checkpoints
└── notebooks/            # <-- experimental notebooks (will convert them to scripts)
```

## Citation
```bibtex
@article{wang2026duomo,
  title={DuoMo: Dual Motion Diffusion for World-space Human Reconstruction},
  author={Wang, Yufu and Ng, Evonne and Shin, Soyong and Khirodkar, Rawal and Dong, Yuan and Su, Zhaoen and Park, Jinhyung and Kitani, Kris and Richard, Alexander and Prada, Fabian and Zollhoefer, Michael},
  year={2026}
}
```

