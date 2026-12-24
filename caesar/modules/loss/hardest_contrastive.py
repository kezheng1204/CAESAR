import torch
from torch.nn import functional as F


def _direction(anchors, candidates, anchor_ids, candidate_ids, known, key_width, margin, reverse):
    distances = torch.cdist(anchors, candidates, compute_mode="use_mm_for_euclid_dist")
    values, nearest = distances.min(dim=1)
    selected = candidate_ids[nearest]
    if reverse:
        keys = selected * key_width + anchor_ids
    else:
        keys = anchor_ids * key_width + selected
    positions = torch.searchsorted(known, keys).clamp_max(len(known) - 1)
    # FCGF discards a selected negative when it is a known positive.
    return F.relu(margin - (values[known[positions] != keys].square() + 1e-7).sqrt()).square()


def hardest_contrastive(source, target, pairs, config):
    """FCGF loss using bounded distance matrices and on-device positive lookup."""
    if not len(pairs):
        return (source.sum() + target.sum()) * 0

    def sample(length, limit):
        return torch.randperm(length, device=source.device)[:limit]

    known = (pairs[:, 0] * len(target) + pairs[:, 1]).sort().values
    if len(pairs) > config["positives"]:
        pairs = pairs[sample(len(pairs), config["positives"])]
    src_ids, tgt_ids = pairs.unbind(dim=1)
    src_pos, tgt_pos = source[src_ids], target[tgt_ids]
    src_subset = sample(len(source), config["negatives"])
    tgt_subset = sample(len(target), config["negatives"])
    positive = F.relu((src_pos - tgt_pos).square().sum(dim=1) - config["positive_margin"])
    negative0 = _direction(
        src_pos, target[tgt_subset], src_ids, tgt_subset, known, len(target),
        config["negative_margin"], reverse=False,
    )
    negative1 = _direction(
        tgt_pos, source[src_subset], tgt_ids, src_subset, known, len(target),
        config["negative_margin"], reverse=True,
    )
    keep = max(1, int(len(positive) * (1 - config["trim_fraction"])))
    negative = (negative0.sum() / max(1, len(negative0)) + negative1.sum() / max(1, len(negative1))) / 2
    return positive.topk(keep, largest=False).values.mean() + negative
