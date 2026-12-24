import math
import random
from pathlib import Path
from statistics import fmean

import numpy as np
import torch
from tqdm import tqdm

from caesar.modules.loss.hardest_contrastive import hardest_contrastive

from .config import common_parser, load_config
from .dataset import make_loader, move_scans, sparse_scan
from .evaluator import BEST_METRICS, correspondence_inliers, validate
from .loss import SemanticPredictiveDistillation
from .model import create_model
from .teacher import Teacher


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def _optimizer(parameters, config, total_steps):
    optimizer = torch.optim.AdamW(
        parameters, lr=config["lr"], betas=tuple(config["betas"]),
        eps=config["eps"], weight_decay=config["weight_decay"],
    )
    warmup_steps = min(config["warmup_steps"], total_steps - 1)
    min_factor = config["min_lr"] / config["lr"]

    def factor(step):
        if step < warmup_steps:
            start = config["warmup_start_factor"]
            return start + (1 - start) * step / warmup_steps
        progress = min(1.0, (step - warmup_steps) / (total_steps - warmup_steps))
        return min_factor + (1 - min_factor) * (1 + math.cos(math.pi * progress)) / 2

    return optimizer, torch.optim.lr_scheduler.LambdaLR(optimizer, factor)


class Trainer:
    def __init__(self, config, data_root, features_root, output_dir, resume):
        self.config = config
        self.device = torch.device("cuda")
        self.output_dir = output_dir
        self.train_loader = make_loader(config, data_root, "train", features_root=features_root)
        self.val_loader = make_loader(config, data_root, "val", (1, config["data"]["max_frame_gap"]))
        self.student = create_model().to(self.device)
        self.teacher = Teacher(create_model().to(self.device), config, self.device)
        self.teacher.synchronize(self.student, decay=0)
        self.spd = SemanticPredictiveDistillation(config["spd"]).to(self.device)

        steps_by_gap = {}
        for gap in {self.training_gap(epoch) for epoch in range(config["train"]["epochs"])}:
            self.train_loader.dataset.set_training_gap(gap)
            steps_by_gap[gap] = len(self.train_loader)
        total_steps = sum(steps_by_gap[self.training_gap(epoch)] for epoch in range(config["train"]["epochs"]))
        parameters = list(self.student.parameters()) + list(self.spd.parameters())
        self.optimizer, self.scheduler = _optimizer(parameters, config["optimizer"], total_steps)
        self.start_epoch = 0
        self.best = {}
        self.first_epoch_ir = None
        if resume:
            self.load_checkpoint(resume)

    def training_gap(self, epoch):
        last_epoch = max(1, self.config["train"]["epochs"] - 1)
        gap_increase = self.config["data"]["max_frame_gap"] - 1
        return 1 + gap_increase * epoch // last_epoch

    def load_checkpoint(self, path):
        state = torch.load(path, map_location="cpu", weights_only=True)
        if state["config"] != self.config:
            raise ValueError("Resume requires the original training configuration")
        self.student.load_state_dict(state["model"])
        self.teacher.model.load_state_dict(state["teacher"])
        self.spd.load_state_dict(state["spd"])
        self.optimizer.load_state_dict(state["optimizer"])
        self.scheduler.load_state_dict(state["scheduler"])
        self.start_epoch = state["epoch"] + 1
        self.best = state["best"]
        self.first_epoch_ir = state["first_epoch_teacher_ir"]

    def save_checkpoint(self, epoch, validation, teacher_metrics):
        improved = []
        for name, aggregate in BEST_METRICS.items():
            value = validation[name]
            if name not in self.best or (value != self.best[name] and aggregate(value, self.best[name]) == value):
                self.best[name] = value
                improved.append(f"best_{name}.pth")
        if "best_IR.pth" in improved:
            improved.append("best.pth")
        state = {
            "config": self.config,
            "epoch": epoch,
            "model": self.student.state_dict(),
            "teacher": self.teacher.model.state_dict(),
            "spd": self.spd.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "validation": validation,
            "best": self.best,
            "teacher_metrics": teacher_metrics,
            "first_epoch_teacher_ir": self.first_epoch_ir,
        }
        latest = self.output_dir / "latest.pth"
        temporary = self.output_dir / ".latest.pth.tmp"
        torch.save(state, temporary)
        temporary.replace(latest)
        for name in improved:
            temporary = self.output_dir / f".{name}.tmp"
            temporary.unlink(missing_ok=True)
            temporary.hardlink_to(latest)
            temporary.replace(self.output_dir / name)

    @torch.no_grad()
    def _measure_teacher(self, batch, source, target, labels):
        measurements = []
        for item, a, b, label in zip(batch, source, target, labels):
            count = len(label.pairs)
            if not count:
                measurements.append((0.0, 0, False))
                continue
            ground_truth = self.train_loader.dataset.relative_pose(item["sequence"], *item["frames"])
            augmented = item["target"]["augmentation"] @ ground_truth @ np.linalg.inv(item["source"]["augmentation"])
            truth = torch.as_tensor(augmented, dtype=a["points"].dtype, device=self.device)
            first, second = label.pairs.T
            inliers = correspondence_inliers(a["points"][first], b["points"][second], truth).sum().item()
            measurements.append((inliers / count, inliers, True))
        return measurements

    def train_step(self, batch, enable_spd):
        source, target = [move_scans(batch, side, self.device) for side in ("source", "target")]
        sparse0, sparse1 = sparse_scan(source, self.device), sparse_scan(target, self.device)
        gaps = [item["frames"][1] - item["frames"][0] for item in batch]
        labels = self.teacher(sparse0, sparse1, source, target, gaps)
        if not any(len(label.pairs) for label in labels):
            return 0.0, source, target, labels

        output0, output1 = self.student(sparse0), self.student(sparse1)
        ids0, ids1 = output0.decomposition_permutations, output1.decomposition_permutations
        contrastive = [
            hardest_contrastive(output0.F[i0], output1.F[i1], label.pairs, self.config["hardest_contrastive"])
            for i0, i1, label in zip(ids0, ids1, labels)
        ]
        loss = torch.stack(contrastive).mean()
        if enable_spd:
            weights = [label.spd_weights for label in labels]
            targets0 = [ids[label.spd_pairs[:, 0]] for ids, label in zip(ids0, labels)]
            targets1 = [ids[label.spd_pairs[:, 1]] for ids, label in zip(ids1, labels)]
            distillation = self.spd(output0, source, targets0, weights) + self.spd(output1, target, targets1, weights)
            loss = loss + self.config["spd"]["weight"] * distillation
        self.optimizer.zero_grad(set_to_none=True)
        loss.backward()
        self.optimizer.step()
        self.scheduler.step()
        return loss.item(), source, target, labels

    def run(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        for epoch in range(self.start_epoch, self.config["train"]["epochs"]):
            seed_everything(self.config["seed"] + epoch)
            gap = self.training_gap(epoch)
            self.train_loader.dataset.set_training_gap(gap)
            self.student.train()
            measurements = []
            progress = tqdm(self.train_loader, desc=f"Epoch {epoch + 1} | Frame gaps 1–{gap}")
            for batch in progress:
                loss, source, target, labels = self.train_step(batch, enable_spd=gap > 1)
                measurements.extend(self._measure_teacher(batch, source, target, labels))
                progress.set_postfix({"loss": f"{loss:.4f}", "Teacher IR": f"{fmean(row[0] for row in measurements):.1%}"})
            teacher_metrics = {
                name: fmean(values)
                for name, values in zip(("IR", "#IN", "coverage"), zip(*measurements))
            }
            if epoch == 0:
                self.first_epoch_ir = teacher_metrics["IR"]
            print(
                f"Epoch {epoch + 1} | Teacher IR {teacher_metrics['IR']:.2%} | "
                f"Teacher #IN {teacher_metrics['#IN']:.1f} | Teacher coverage {teacher_metrics['coverage']:.2%}",
                flush=True,
            )

            decay = self.config["train"]["ema_decay"] if gap > 1 else 0
            self.teacher.synchronize(self.student, decay)
            results = validate(self.student, self.val_loader, self.device, self.config["seed"])
            print(
                f"Epoch {epoch + 1} | Validation IR {100 * results['IR']:.2f}% | "
                f"FMR {100 * results['FMR']:.2f}% | RMSE {results['RMSE']:.3f} m",
                flush=True,
            )
            self.save_checkpoint(epoch, results, teacher_metrics)


def main():
    parser = common_parser("Train CAESAR with FCGF and precomputed SphereFormer features")
    parser.add_argument("--features-root", type=Path, help="Separate root for sequences/NN/sphere32")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    config = load_config(args.config)
    seed_everything(config["seed"])
    Trainer(config, args.data_root, args.features_root, args.output_dir, args.resume).run()


if __name__ == "__main__":
    main()
