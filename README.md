<h1 align="center">CAESAR</h1>
<h3 align="center">Unsupervised Point Cloud Registration via Training-Time Semantic Guidance</h3>

<p align="center">
  Kezheng Xiong*, Shiyun Xu*, Sheng Ao, Siqi Shen, Cheng Wang, and Chenglu Wen<br>
  Xiamen University · ECCV 2026<br>
  <sub>* Equal contribution</sub>
</p>

<p align="center">
  <a href="https://doi.org/10.1007/978-3-032-37464-6_26">ECCV proceedings</a> ·
  <a href="https://arxiv.org/abs/2609.15228">arXiv</a> ·
  <a href="#installation">Installation</a> ·
  <a href="#kitti-odometry">KITTI workflow</a> ·
  <a href="#citation">Citation</a>
</p>

## Overview

Outdoor LiDAR scans often contain repeated structures and sparse returns, making it hard to mine reliable correspondences from geometry alone. CAESAR uses a frozen 3D segmentation model during training to guide a teacher–student registration framework. The student learns from correspondence pseudo-labels without ground-truth poses in the training loss or semantic annotations on the registration scans. At inference, CAESAR uses only the trained FCGF descriptor network and a pose estimator like RANSAC, with no segmentation overhead.

<p align="center">
  <img src="assets/pipeline.png" alt="CAESAR training pipeline showing semantic-guided correspondence re-matching, teacher refinement and label mining, and student distillation" width="100%">
</p>

- **Dual-Cue Guided Re-Matching (DCRM)** uses geometric saliency and semantic similarity to recover candidate correspondences that nearest-neighbor matching overlooks.
- **Semantic-Geometric Label Mining (SGLM)** refines the teacher's descriptors per batch and mines pseudo-labels that agree geometrically and semantically.
- **Semantic Predictive Distillation (SPD)** teaches the student to predict semantic features from context, strengthening the descriptors used for registration.

CAESAR improves mean registration recall over previous methods. This repository provides code for training, evaluation, and exporting semantic features from a pretrained SphereFormer model.

## Installation

The registration package requires **Python 3.10 or newer**. Training and evaluation require an **NVIDIA GPU with CUDA**.

| Dependency | Used for | Setup |
|:---|:---|:---|
| PyTorch with CUDA | Training and evaluation | [PyTorch installation](https://pytorch.org/get-started/locally/) |
| MinkowskiEngine | Sparse FCGF convolutions and voxel quantization | [MinkowskiEngine installation](https://github.com/NVIDIA/MinkowskiEngine#installation) |
| PyTorch3D | Nearest-neighbor search and local coordinate frames during training | [PyTorch3D installation](https://github.com/facebookresearch/pytorch3d/blob/main/INSTALL.md) |
| Open3D ≥ 0.19, NumPy, SciPy, PyYAML, tqdm | RANSAC evaluation, data processing, configuration, and progress reporting | Installed with `pip install -e .` |
| SphereFormer, spconv, and SpTr | Offline semantic feature export | [SphereFormer setup](https://github.com/JIA-Lab-research/SphereFormer#environment) |

Create a Python environment for registration.

```bash
conda create -n caesar python=3.11 pip
conda activate caesar
```

Install PyTorch first, then install MinkowskiEngine and PyTorch3D for the same PyTorch and CUDA combination. Install CAESAR from the repository root.

```bash
python -m pip install -e .
```

## KITTI Odometry

### Prepare the data

Download the Velodyne scans, calibration files, and ground-truth poses from the [KITTI Odometry benchmark](https://www.cvlibs.net/datasets/kitti/eval_odometry.php). During training, the code uses ground-truth poses only to compute teacher diagnostic metrics. 

```text
KITTI_ROOT/
├── sequences/
│   ├── 00/
│   │   ├── calib.txt
│   │   └── velodyne/
│   │       └── 000000.bin
│   └── ...
└── poses/
    ├── 00.txt
    └── ...
```

You can also place each pose file at `KITTI_ROOT/sequences/NN/poses.txt`.

### Export semantic features

Follow the [preprocessing guide](preprocessing/README.md) to export semantic features into `FEATURES_ROOT`. Training reads the exported features for sequences 00–05. The trained FCGF descriptor network takes raw scans as input during validation and testing.

### Train

Return to the CAESAR environment and run the installed training command.

```bash
caesar-train \
  --data-root /path/to/KITTI_ROOT \
  --features-root /path/to/FEATURES_ROOT \
  --output-dir outputs/kitti-fcgf
```

The trainer writes `latest.pth` after each epoch and saves a checkpoint for each validation metric when it improves. `best_IR.pth`, `best_FMR.pth`, and `best_RMSE.pth` tracks the best metrics, respectively. To resume, append `--resume outputs/kitti-fcgf/latest.pth` and use the original training configuration.

### Evaluate

Use a checkpoint from training. The evaluator extracts FCGF descriptors from the raw scans and estimates rigid transforms with Open3D RANSAC.

```bash
caesar-test \
  --data-root /path/to/KITTI_ROOT \
  --checkpoint outputs/kitti-fcgf/best.pth \
  --results outputs/kitti-fcgf/test-results.json
```

To customize training or evaluation, copy [the template configuration](experiments/kitti_fcgf/configs/template.yaml), edit it, and pass its path with `--config`.

## Citation

```bibtex
@inproceedings{xiong2026unsupervised,
  title={Unsupervised Point Cloud Registration via Training-Time Semantic Guidance},
  author={Xiong, Kezheng and Xu, Shiyun and Ao, Sheng and Shen, Siqi and Wang, Cheng and Wen, Chenglu},
  booktitle={Computer Vision -- ECCV 2026},
  pages={481--499},
  year={2026},
  publisher={Springer Nature Switzerland},
  doi={10.1007/978-3-032-37464-6_26}
}
```

## Acknowledgments

We thank the authors of the following projects for sharing the code, statistics, and pretrained models used in this work.

- FCGF provides the sparse descriptor backbone. [FCGF](https://github.com/chrischoy/FCGF)
- SC²-PCR provides robust outlier rejection for pseudo-label mining. [SC²-PCR](https://github.com/ZhiChen902/SC2-PCR)
- EYOC provides the precomputed range-similarity statistics used to filter candidate correspondences. [EYOC](https://github.com/liuQuan98/EYOC)
- SphereFormer provides the pretrained model used to extract semantic features. [SphereFormer](https://github.com/JIA-Lab-research/SphereFormer)

