import MinkowskiEngine as ME
import torch
from torch import nn
from torch.nn import functional as F

from caesar.datasets.kitti.odometry import SEMANTIC_DIM
from caesar.modules.fcgf.residual_block import BasicBlock


def with_features(sparse, features):
    return ME.SparseTensor(
        features, coordinate_map_key=sparse.coordinate_map_key,
        coordinate_manager=sparse.coordinate_manager,
    )


class SemanticPredictiveDistillation(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.config = config
        self.channels = 32 - int(2 * round(32 * config["mask_ratio"] / 2))
        self.decoder = nn.Sequential(
            ME.MinkowskiLinear(self.channels, self.channels * 2),
            BasicBlock(self.channels * 2, self.channels * 2, bn_momentum=0.05, D=3),
            ME.MinkowskiLinear(self.channels * 2, SEMANTIC_DIM),
        )

    def forward(self, sparse, scans, point_indices, weights):
        indices = torch.cat(point_indices)
        if not len(indices):
            return sparse.F.sum() * 0
        weights = torch.cat(weights)
        features = sparse.F.clone()
        features += torch.randn_like(features) * self.config["noise_std"]
        features[indices] = 0
        keep = torch.rand_like(features).topk(self.channels, dim=1).indices.sort(dim=1).values
        predictions = self.decoder(with_features(sparse, features.gather(1, keep))).F
        semantics = torch.empty((len(features), SEMANTIC_DIM), device=features.device)
        for ids, scan in zip(sparse.decomposition_permutations, scans):
            semantics[ids] = scan["semantics"]
        error = F.smooth_l1_loss(
            predictions[indices], semantics[indices], reduction="none", beta=self.config["beta"],
        ).mean(dim=1)
        return (error * weights).sum() / len(scans)
