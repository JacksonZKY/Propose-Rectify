import random
from torch.utils.data import Sampler


class BatchSampler(Sampler):
    """Class-balanced distributed batch sampler for training."""

    def __init__(self, dataset, batch_size, world_size=1, rank=0, seed=42):
        super().__init__()
        self.dataset = dataset
        self.batch_size = batch_size
        self.world_size = world_size
        self.rank = rank
        self.rng = random.Random(seed)

        self.indices_by_class = {
            0: [],
            1: [],
        }

        for idx in range(len(dataset)):
            cls = dataset.cls_labels[idx]
            self.indices_by_class[cls].append(idx)

        print(f"\nRank {self.rank} - Dataset statistics:")
        for cls in self.indices_by_class:
            print(f"Class {cls}: {len(self.indices_by_class[cls])} images")

        self.original_indices = {cls: indices.copy() for cls, indices in self.indices_by_class.items()}

    def _build_all_batches(self, rng):
        class_batches = {}
        for cls, orig in self.original_indices.items():
            indices = list(orig)
            if len(indices) < self.batch_size:
                continue
            rng.shuffle(indices)
            batches = [
                indices[i : i + self.batch_size]
                for i in range(0, len(indices) - self.batch_size + 1, self.batch_size)
            ]
            if batches:
                class_batches[cls] = batches

        if not class_batches:
            return []

        all_batches = []
        max_batches = max(len(batches) for batches in class_batches.values())
        for _ in range(max_batches):
            for cls in class_batches:
                sample_idx = rng.randint(0, len(class_batches[cls]) - 1)
                all_batches.append(class_batches[cls][sample_idx])
        return all_batches

    def _slice_for_rank(self, all_batches):
        if self.world_size <= 1:
            return all_batches
        num_batches = len(all_batches)
        num_batches_per_rank = num_batches // self.world_size
        start_idx = self.rank * num_batches_per_rank
        end_idx = num_batches if self.rank == self.world_size - 1 else (self.rank + 1) * num_batches_per_rank
        return all_batches[start_idx:end_idx]

    def __iter__(self):
        all_batches = self._build_all_batches(self.rng)
        return iter(self._slice_for_rank(all_batches))

    def __len__(self):
        counts = [len(v) // self.batch_size for v in self.original_indices.values() if len(v) >= self.batch_size]
        if not counts:
            return 0
        total_batches = max(counts) * len(counts)
        if self.world_size <= 1:
            return total_batches
        per_rank = total_batches // self.world_size
        if self.rank == self.world_size - 1:
            return total_batches - per_rank * (self.world_size - 1)
        return per_rank


class DistributedEvalSampler(Sampler):
    """Deterministic sequential batch sampler without replacement or duplication across ranks."""

    def __init__(self, dataset, world_size=1, rank=0):
        super().__init__()
        self.dataset = dataset
        self.world_size = max(1, world_size)
        self.rank = rank
        self.indices = list(range(self.rank, len(self.dataset), self.world_size))

    def __iter__(self):
        for idx in self.indices:
            yield [idx]

    def __len__(self):
        return len(self.indices)
