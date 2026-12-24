import MinkowskiEngine as ME
import torch
from torch.utils.data import DataLoader

from caesar.datasets.kitti.odometry import KittiPairs


def collate_pairs(samples):
    return samples


def make_loader(config, root, split, distance_bin=None, features_root=None):
    training = split == "train"
    dataset = KittiPairs(root, split, config["data"], distance_bin, features_root)
    return DataLoader(
        dataset,
        batch_size=config["train"]["batch_size"] if training else 1,
        shuffle=training,
        num_workers=config["data"]["workers"],
        collate_fn=collate_pairs,
        pin_memory=True,
    )


def sparse_scan(scans, device):
    coordinates = ME.utils.batched_coordinates([scan["coordinates"] for scan in scans], device=device)
    features = torch.ones((len(coordinates), 1), device=device)
    return ME.SparseTensor(
        features, coordinates=coordinates, minkowski_algorithm=ME.MinkowskiAlgorithm.MEMORY_EFFICIENT,
    )


def move_scans(batch, side, device):
    return [
        {key: value.to(device, non_blocking=True) for key, value in item[side].items() if torch.is_tensor(value)}
        for item in batch
    ]
