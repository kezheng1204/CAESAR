from dataclasses import dataclass
from importlib.resources import files

import numpy as np
import torch
from pytorch3d.ops import estimate_pointcloud_local_coord_frames, knn_points
from torch import nn
from torch.nn import functional as F

from caesar.datasets.kitti.odometry import SEMANTIC_DIM
from caesar.modules.fcgf.residual_block import BasicBlock
from caesar.modules.sc2pcr.SC2_PCR import Matcher, transform

from .loss import with_features


def nearest(query, reference, k=1):
    result = knn_points(query[None], reference[None], K=min(k, len(reference)))
    return result.dists[0], result.idx[0]


class TeacherRefiner(nn.Module):
    def __init__(self):
        super().__init__()
        self.geometry = nn.Linear(32, 32)
        self.semantics = nn.Linear(SEMANTIC_DIM, 32)
        self.residual = BasicBlock(32, 32, bn_momentum=0.05, D=3)
        self.residual_output = nn.Linear(32, 32)
        self.reconstruction = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, SEMANTIC_DIM))
        self.refiner = nn.Sequential(nn.Linear(32, 64), nn.ReLU(), nn.Linear(64, 32))
        self.gate = nn.Parameter(torch.zeros(()))
        nn.init.zeros_(self.refiner[-1].weight)
        nn.init.zeros_(self.refiner[-1].bias)

    def forward(self, geometry, semantics):
        difference = self.semantics(semantics) - self.geometry(geometry.F)
        residual = self.residual_output(self.residual(with_features(geometry, difference)).F)
        gate = self.gate.tanh()
        latent = geometry.F + gate * residual.detach()
        reconstruction = self.reconstruction(geometry.F + gate.detach() * residual)
        return latent + self.refiner(latent), reconstruction


@dataclass
class Candidates:
    query: torch.Tensor
    neighbors: torch.Tensor
    rank: torch.Tensor
    scores: torch.Tensor

    def pairs(self):
        match = self.neighbors.gather(1, self.rank[:, None]).squeeze(1)
        return torch.stack((self.query, match), dim=1)

    def reranking_loss(self, query_features, target_features, temperature):
        if not len(self.query):
            return query_features.sum() * 0
        similarities = F.cosine_similarity(
            query_features[self.query, None], target_features[self.neighbors], dim=-1,
        )
        return F.cross_entropy(similarities / temperature, self.rank)


@dataclass
class Labels:
    pairs: torch.Tensor
    spd_pairs: torch.Tensor
    spd_weights: torch.Tensor


def _prepare_scan(scan, geometry_neighbors):
    points = scan["points"]
    if len(points) < 3:
        saliency = points.new_zeros(len(points))
    else:
        eigenvalues, _ = estimate_pointcloud_local_coord_frames(
            points[None], neighborhood_size=min(geometry_neighbors, len(points) - 1),
            disambiguate_directions=False,
        )
        eigenvalues = eigenvalues[0].clamp_min(0)
        saliency = eigenvalues[:, 0] / eigenvalues.sum(dim=1).clamp_min(1e-8)
    log_probs = scan["logits"].log_softmax(dim=1)
    probabilities = log_probs.exp()
    return {
        **scan,
        "saliency": saliency,
        "probabilities": probabilities,
        "entropy": -(probabilities * log_probs).sum(dim=1),
        "normalized_semantics": F.normalize(scan["semantics"], dim=1),
    }


def _quality(source, target, first, second):
    p, q = source["probabilities"][first], target["probabilities"][second]
    h_p, h_q = source["entropy"][first], target["entropy"][second]
    mixture = (p + q) / 2
    h_mix = -(mixture * mixture.clamp_min(1e-8).log()).sum(dim=-1)
    mean_entropy = (h_p + h_q) / 2
    jsd = (h_mix - mean_entropy).clamp_min(0)
    confidence = mean_entropy / np.log(p.size(-1))
    cosine = (source["normalized_semantics"][first] * target["normalized_semantics"][second]).sum(dim=-1)
    semantic = ((1 + cosine.clamp(-1, 1)) / 2) * torch.exp(-confidence * jsd)
    return source["saliency"][first] * target["saliency"][second] * semantic


def _volume(features, config):
    centered = features - features.mean(dim=0)
    covariance = centered.T @ centered / max(1, len(features) - 1)
    identity = torch.eye(features.size(1), device=features.device, dtype=features.dtype)
    logdet = torch.linalg.slogdet(identity + covariance / config["volume_epsilon"] ** 2).logabsdet
    return -0.5 * config["volume_weight"] * logdet


class Teacher:
    def __init__(self, model, config, device):
        self.model = model.eval().requires_grad_(False)
        self.dcrm = config["dcrm"]
        self.satr = config["satr"]
        self.rls = config["rls"]
        self.spd = config["spd"]
        self.matcher = Matcher(inlier_threshold=self.rls["consensus_threshold"])
        # The precomputed range-similarity statistics come from EYOC [CVPR 24].
        # https://github.com/liuQuan98/EYOC
        resource = files("caesar.datasets.kitti").joinpath("range_similarity.npz")
        with resource.open("rb") as handle, np.load(handle) as arrays:
            self.range_maps = [torch.as_tensor(arrays[str(i)], device=device) for i in range(6)]

    @torch.no_grad()
    def synchronize(self, student, decay):
        student_state = student.state_dict()
        for name, current in self.model.state_dict().items():
            value = student_state[name]
            if current.is_floating_point():
                current.lerp_(value, 1 - decay)
            else:
                current.copy_(value)

    def _reselect(self, source, target, src_features, tgt_features, gap):
        _, neighbors = nearest(src_features, tgt_features, self.dcrm["candidates"])
        query = torch.arange(len(src_features), device=src_features.device)
        scores, rank = _quality(source, target, query[:, None], neighbors).max(dim=1)
        match = neighbors.gather(1, rank[:, None]).squeeze(1)
        # Apply EYOC's measure for filtering.
        group = min(gap // 5, 5)
        grid = self.range_maps[group]
        first, second = source["ranges"], target["ranges"][match]
        x = (torch.minimum(first, second) / 5).long().clamp(0, grid.size(1) - 1)
        widths = (1, 1.5, 2, 2.5, 2.5, 2.5)
        y = ((first - second).abs() / widths[group]).long().clamp(0, grid.size(0) - 1)
        valid = (grid[y, x] > self.dcrm["range_similarity_threshold"]).nonzero().flatten()
        count = min(len(valid), self.dcrm["proposals_per_direction"])
        keep = valid[scores[valid].topk(count).indices]
        return Candidates(query[keep], neighbors[keep], rank[keep], scores[keep])

    @torch.no_grad()
    def _mine(self, source, target, features0, features1, gaps):
        selections = []
        for a, b, f0, f1, gap in zip(source, target, features0, features1, gaps):
            f0, f1 = F.normalize(f0, dim=1), F.normalize(f1, dim=1)
            forward = self._reselect(a, b, f0, f1, gap)
            backward = self._reselect(b, a, f1, f0, gap)
            selections.append((forward, backward))
        return selections

    def _refine(self, encoded0, encoded1, source, target, gaps):
        refiner = TeacherRefiner().to(encoded0.F.device)
        optimizer = torch.optim.SGD(refiner.parameters(), lr=self.satr["lr"], weight_decay=1e-5)
        scheduler = torch.optim.lr_scheduler.OneCycleLR(
            optimizer, max_lr=self.satr["lr"], total_steps=self.satr["iterations"],
            # Avoid a zero-length warmup cycle for short per-batch runs.
            pct_start=0.3 if self.satr["iterations"] != 1 else 0.5,
        )
        indices0, indices1 = encoded0.decomposition_permutations, encoded1.decomposition_permutations
        sem0 = torch.empty_like(encoded0.F)
        sem1 = torch.empty_like(encoded1.F)
        for ids, scan in zip(indices0, source):
            sem0[ids] = scan["semantics"]
        for ids, scan in zip(indices1, target):
            sem1[ids] = scan["semantics"]

        last_rank = None
        for _ in range(self.satr["iterations"]):
            refined0, reconstructed0 = refiner(encoded0, sem0)
            refined1, reconstructed1 = refiner(encoded1, sem1)
            features0 = [refined0[ids] for ids in indices0]
            features1 = [refined1[ids] for ids in indices1]
            selections = self._mine(source, target, features0, features1, gaps)
            ranks = torch.cat([s.rank for pair in selections for s in pair])
            rank = 1 + ranks.float().mean().item() if len(ranks) else None
            temperature = self.satr["temperature"]
            reranking = [
                forward.reranking_loss(f0, f1, temperature) + backward.reranking_loss(f1, f0, temperature)
                for (forward, backward), f0, f1 in zip(selections, features0, features1)
            ]
            reconstruction = F.mse_loss(reconstructed0, sem0) + F.mse_loss(reconstructed1, sem1)
            volume = _volume(refined0, self.satr) + _volume(refined1, self.satr)
            loss = torch.stack(reranking).mean() + reconstruction + volume
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            scheduler.step()
            if rank is not None and last_rank is not None and abs(rank - last_rank) < self.satr["rank_tolerance"]:
                break
            last_rank = rank

        # Keep the refiner in training mode so the final pass uses batch statistics.
        with torch.no_grad():
            refined0, _ = refiner(encoded0, sem0)
            refined1, _ = refiner(encoded1, sem1)
        return [refined0[ids] for ids in indices0], [refined1[ids] for ids in indices1]

    @torch.no_grad()
    def _select_labels(self, source, target, features0, features1, candidates):
        forward, backward = candidates
        pairs = torch.cat((forward.pairs(), backward.pairs().flip(dims=(1,))))
        pairs = torch.unique(pairs, dim=0)
        if len(pairs) < 3:
            return Labels(pairs[:0], pairs[:0], features0.new_empty(0))

        points0, points1 = source["points"], target["points"]
        scores = _quality(source, target, *pairs.T)
        best = scores.topk(min(len(scores), 8000)).indices
        pairs, scores = pairs[best], scores[best]
        src, tgt = points0[pairs[:, 0]], points1[pairs[:, 1]]
        hypotheses = self.matcher.propose(src, tgt, self.rls["hypotheses"])
        hypotheses = torch.stack([self.matcher.refine(src, tgt, pose, 2) for pose in hypotheses])
        residuals = (transform(src, hypotheses) - tgt).norm(dim=-1)
        consensus = residuals < self.rls["consensus_threshold"]
        weighted_count = (consensus * scores).sum(dim=1)  # Inlier count times mean inlier quality.
        pose = hypotheses[weighted_count.argmax()]

        distances, match = nearest(transform(points0, pose), points1)
        first = (distances[:, 0] <= self.rls["rediscovery_radius"] ** 2).nonzero().flatten()
        second = match[first, 0]
        quality = _quality(source, target, first, second)
        order = quality.topk(min(len(quality), self.rls["max_labels"])).indices
        pairs = torch.stack((first[order], second[order]), dim=1)
        weights = quality[order]
        if not len(pairs):
            return Labels(pairs, pairs, weights)

        # A distillation target must be a mutual descriptor match in the full refined scans.
        f0, f1 = F.normalize(features0, dim=1), F.normalize(features1, dim=1)
        first, second = pairs.T
        _, to_target = nearest(f0[first], f1)
        _, to_source = nearest(f1[second], f0)
        mutual = ((to_target[:, 0] == second) & (to_source[:, 0] == first)).nonzero().flatten()
        selected = mutual[:self.spd["targets_per_pair"]]
        return Labels(pairs, pairs[selected], weights[selected])

    def __call__(self, sparse0, sparse1, source, target, gaps):
        with torch.no_grad():
            encoded0 = self.model(sparse0)
            encoded1 = self.model(sparse1)
            source = [_prepare_scan(scan, self.dcrm["geometry_neighbors"]) for scan in source]
            target = [_prepare_scan(scan, self.dcrm["geometry_neighbors"]) for scan in target]
        features0, features1 = self._refine(encoded0, encoded1, source, target, gaps)
        selections = self._mine(source, target, features0, features1, gaps)
        return [
            self._select_labels(a, b, f0, f1, candidates)
            for a, b, f0, f1, candidates in zip(source, target, features0, features1, selections)
        ]
