from pathlib import Path

import MinkowskiEngine as ME
import numpy as np
import torch
from scipy.spatial.transform import Rotation
from torch.utils.data import Dataset


SPLITS = {"train": range(6), "val": range(6, 8), "test": range(8, 11)}
DISTANCE_BINS = ((40, 50), (30, 40), (20, 30), (10, 20), (5, 10))
SEMANTIC_FOLDER = "sphere32"
SEMANTIC_CLASSES = 19
SEMANTIC_DIM = 32


def _homogeneous(rows):
    rows = np.asarray(rows).reshape(-1, 3, 4)
    matrices = np.broadcast_to(np.eye(4), (len(rows), 4, 4)).copy()
    matrices[:, :3, :] = rows
    return matrices


def _augment(points, scale):
    axis = np.random.rand(3) - 0.5
    axis /= np.linalg.norm(axis)
    angle = (np.random.rand() - 0.5) * np.deg2rad(np.pi / 4)
    rotation = Rotation.from_rotvec(axis * angle).as_matrix()
    transform = np.eye(4)
    transform[:3, :3] = scale * rotation
    transform[:3, 3] = -scale * (rotation @ points.mean(axis=0))
    points = points @ transform[:3, :3].T + transform[:3, 3]
    return points.astype(np.float32), transform


class KittiPairs(Dataset):
    def __init__(self, root, split, config, distance_bin=None, features_root=None):
        self.root = Path(root)
        self.features_root = Path(features_root) if features_root else self.root
        self.split = split
        self.config = config
        self.frames = {}
        self.poses = {}
        self.pairs = []
        for seq in SPLITS[split]:
            folder = self.scan_folder(seq)
            frames = {int(path.stem) for path in folder.glob("*.bin")}
            if len(frames) < 2:
                raise FileNotFoundError(f"Expected KITTI frame files under {folder}")
            self.frames[seq] = frames
            if split != "train":
                self.pairs.extend(self._distance_pairs(seq, distance_bin))
        if split == "train":
            self.set_training_gap(1)
        elif split == "test":
            self.pairs = self.pairs[::3]
        if not self.pairs:
            raise ValueError(f"No pairs for KITTI {split} {distance_bin or ''}")

    def scan_folder(self, seq):
        if self.split == "train":
            return self.features_root / "sequences" / f"{seq:02d}" / SEMANTIC_FOLDER
        return self.root / "sequences" / f"{seq:02d}" / "velodyne"

    def _load_poses(self, seq):
        if seq not in self.poses:
            sequence = self.root / "sequences" / f"{seq:02d}"
            pose_path = sequence / "poses.txt"
            if not pose_path.is_file():
                pose_path = self.root / "poses" / f"{seq:02d}.txt"
            with (sequence / "calib.txt").open() as calibration:
                entries = dict(line.strip().split(":", 1) for line in calibration if ":" in line)
            extrinsic = _homogeneous(np.fromstring(entries["Tr"], sep=" "))[0]
            camera_poses = _homogeneous(np.loadtxt(pose_path, ndmin=2))
            self.poses[seq] = np.linalg.inv(extrinsic) @ camera_poses @ extrinsic
        return self.poses[seq]

    def relative_pose(self, seq, first, second):
        poses = self._load_poses(seq)
        return np.linalg.solve(poses[second], poses[first])

    def set_training_gap(self, maximum):
        pairs = []
        for seq, frames in self.frames.items():
            rng = np.random.RandomState(0)
            first = min(frames)
            while first in frames:
                gap = rng.randint(1, maximum + 1)
                second = first + gap
                if second in frames:
                    pairs.append((seq, first, second))
                    first += 11
                else:
                    first += 1
        self.pairs = pairs

    def _distance_pairs(self, seq, distance_bin):
        low, high = distance_bin
        frames = self.frames[seq]
        positions = self._load_poses(seq)[:, :3, 3]
        rng = np.random.RandomState(0)
        pairs = []
        first = min(frames)
        while first in frames:
            threshold = rng.uniform(low, high)
            distances = np.linalg.norm(
                positions[first:first + int(10 * high)] - positions[first], axis=1
            )
            crossing = np.flatnonzero(distances > threshold)
            second = first + int(crossing[0]) - 1 if crossing.size else first
            if second > first and second in frames:
                pairs.append((seq, first, second))
                first += 11
            else:
                first += 1
        return pairs

    def _scan(self, seq, frame, scale):
        path = self.scan_folder(seq) / f"{frame:06d}.bin"
        training = self.split == "train"
        width = 3 + SEMANTIC_CLASSES + SEMANTIC_DIM if training else 4
        data = np.fromfile(path, dtype="<f4")
        if not data.size or data.size % width or not np.isfinite(data).all():
            raise ValueError(f"Expected finite float32 rows of width {width} in {path}")
        data = data.reshape(-1, width)
        points = data[:, :3]
        if training:
            ranges = np.linalg.norm(points, axis=1)
            points, augmentation = _augment(points, scale)
        coordinates = np.floor(points / self.config["voxel_size"]).astype(np.int32)
        coordinates, keep = ME.utils.sparse_quantize(coordinates, return_index=True)
        scan = {"points": torch.from_numpy(points[keep]), "coordinates": torch.as_tensor(coordinates)}
        if training:
            scan.update(
                ranges=torch.from_numpy(ranges[keep]),
                augmentation=augmentation,
                logits=torch.from_numpy(data[keep, 3:3 + SEMANTIC_CLASSES]),
                semantics=torch.from_numpy(data[keep, 3 + SEMANTIC_CLASSES:]),
            )
        return scan

    def __getitem__(self, index):
        seq, first, second = self.pairs[index]
        scale = 1.0
        if self.split == "train" and np.random.rand() < 0.95:
            scale = np.random.uniform(self.config["min_scale"], self.config["max_scale"])
        sample = {
            "sequence": seq, "frames": (first, second),
            "source": self._scan(seq, first, scale), "target": self._scan(seq, second, scale),
        }
        if self.split != "train":
            sample["transform"] = self.relative_pose(seq, first, second)
        return sample

    def __len__(self):
        return len(self.pairs)
