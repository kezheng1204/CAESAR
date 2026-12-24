"""Run from the root of an official SphereFormer checkout in its own environment."""

import argparse
from pathlib import Path

import numpy as np
import spconv.pytorch as spconv
import torch

from model.unet_spherical_transformer import Semantic
from util import config as sphere_config
from util.data_util import data_prepare


def build_model(cfg, weights):
    voxel_size = np.asarray(cfg.voxel_size, dtype=np.float32)
    window = voxel_size * cfg.patch_size * cfg.window_size
    spherical_window = np.asarray(cfg.window_size_sphere, dtype=np.float32)
    if cfg.classes != 19 or cfg.m != 32 or cfg.input_c != 4 or cfg.xyz_norm:
        raise ValueError("Use the SemanticKITTI SphereFormer configuration with 19 classes, "
                         "32 channels, four input channels and xyz_norm disabled")
    model = Semantic(
        input_c=cfg.input_c, m=cfg.m, classes=cfg.classes, block_reps=cfg.block_reps,
        block_residual=cfg.block_residual, layers=cfg.layers, window_size=window,
        window_size_sphere=spherical_window, quant_size=window / cfg.quant_size_scale,
        quant_size_sphere=spherical_window / cfg.quant_size_scale, rel_query=cfg.rel_query,
        rel_key=cfg.rel_key, rel_value=cfg.rel_value, drop_path_rate=cfg.drop_path_rate,
        window_size_scale=cfg.window_size_scale, grad_checkpoint_layers=cfg.grad_checkpoint_layers,
        sphere_layers=cfg.sphere_layers, a=cfg.a,
    )
    checkpoint = torch.load(weights, map_location="cpu")
    state = checkpoint.get("state_dict", checkpoint)
    model.load_state_dict({key[7:] if key.startswith("module.") else key: value for key, value in state.items()})
    return model.cuda().eval(), voxel_size


@torch.no_grad()
def extract(path, destination, model, voxel_size):
    points = np.fromfile(path, dtype="<f4").reshape(-1, 4)
    if not len(points):
        raise ValueError(f"Empty LiDAR scan in {path}")
    # SphereFormer extracts semantic features with LiDAR intensity set to zero.
    points[:, 3] = 0
    coordinates, xyz, features, _, _ = data_prepare(
        points[:, :3], points, np.zeros(len(points), dtype=np.uint8),
        split="val", voxel_size=voxel_size, xyz_norm=False,
    )
    batch = torch.zeros(len(coordinates), dtype=torch.long)
    indices = torch.cat((batch[:, None], coordinates), dim=1).int()
    spatial_shape = (coordinates.max(dim=0).values + 1).clamp_min(128).tolist()
    sparse = spconv.SparseConvTensor(features.cuda(), indices.cuda(), spatial_shape, batch_size=1)

    # Capture the contextual embeddings entering the classifier in upstream SphereFormer.
    captured = []

    def capture_embedding(_layer, inputs):
        captured.append(inputs[0])

    hook = model.linear.register_forward_pre_hook(capture_embedding)
    try:
        logits = model(sparse, xyz.cuda(), batch.cuda())
    finally:
        hook.remove()
    if isinstance(logits, tuple):
        logits = logits[0]
    embeddings, = captured
    if logits.shape != (len(xyz), 19) or embeddings.shape != (len(xyz), 32):
        raise RuntimeError(f"Unexpected output for {path}: {logits.shape}, {embeddings.shape}")

    records = torch.cat((xyz, logits.cpu(), embeddings.cpu()), dim=1).numpy().astype("<f4", copy=False)
    temporary = destination.with_suffix(".bin.tmp")
    records.tofile(temporary)
    temporary.replace(destination)


def main():
    parser = argparse.ArgumentParser(description="Export CAESAR features using SemanticKITTI SphereFormer")
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--kitti-root", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    args = parser.parse_args()
    cfg = sphere_config.load_cfg_from_cfg_file(str(args.config))
    model, voxel_size = build_model(cfg, args.weights)
    for seq in range(8):
        scan_folder = args.kitti_root / "sequences" / f"{seq:02d}" / "velodyne"
        scans = sorted(scan_folder.glob("*.bin"))
        if not scans:
            raise FileNotFoundError(f"No KITTI scans found in {scan_folder}")
        destination = args.output_root / "sequences" / f"{seq:02d}" / "sphere32"
        destination.mkdir(parents=True, exist_ok=True)
        for path in scans:
            extract(path, destination / path.name, model, voxel_size)
        print(f"Sequence {seq:02d} | Exported {len(scans)} scans", flush=True)


if __name__ == "__main__":
    main()
