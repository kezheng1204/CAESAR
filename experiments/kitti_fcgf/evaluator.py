from statistics import fmean

import torch

from caesar.modules.sc2pcr.SC2_PCR import rigid_transform, transform

from .dataset import move_scans, sparse_scan
from .teacher import nearest


BEST_METRICS = {"IR": max, "FMR": max, "RMSE": min}


def correspondence_inliers(points0, points1, truth):
    return (transform(points0, truth) - points1).norm(dim=1) < 0.3


def inlier_ratio(points0, points1, truth):
    return correspondence_inliers(points0, points1, truth).float().mean().item()


@torch.no_grad()
def validate(model, loader, device, seed):
    model.eval()
    rng = torch.Generator(device=device).manual_seed(seed)
    results = []
    for batch in loader:
        source, target = [move_scans(batch, side, device) for side in ("source", "target")]
        descriptors0 = model(sparse_scan(source, device)).F
        descriptors1 = model(sparse_scan(target, device)).F
        points0, points1 = source[0]["points"], target[0]["points"]
        keep0 = torch.randperm(len(points0), device=device, generator=rng)[:5000]
        keep1 = torch.randperm(len(points1), device=device, generator=rng)[:5000]
        _, match = nearest(descriptors0[keep0], descriptors1[keep1])
        matched0, matched1 = points0[keep0], points1[keep1[match[:, 0]]]
        truth = torch.as_tensor(batch[0]["transform"], device=device, dtype=points0.dtype)
        estimate = rigid_transform(matched0[None], matched1[None], matched0.new_ones((1, len(matched0))))[0]
        ir = inlier_ratio(matched0, matched1, truth)
        # The metric logged as RMSE is the mean pointwise alignment error.
        error = (transform(points0, estimate) - transform(points0, truth)).norm(dim=1).mean().item()
        # FMR is the fraction of scan pairs with an inlier ratio above 5%.
        results.append((ir, float(ir > 0.05), error))
    return {name: fmean(values) for name, values in zip(BEST_METRICS, zip(*results))}
