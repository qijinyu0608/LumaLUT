import torch
from torch.utils.data import DataLoader


class Resident:
    """Cache uint8 CHW inputs on CUDA, preserving the CPU sampler and flip RNG."""
    def __init__(self, data, batch, device, generator=None):
        self.indices = DataLoader(range(len(data)), batch_size=batch,
                                  shuffle=data.augment, generator=generator)
        self.augment = data.augment
        data.augment = False
        self.images = []
        for start in range(0, len(data), 64):
            rows = [data[i] for i in range(start, min(len(data), start + 64))]
            if not self.images:
                self.images = [torch.empty((len(data), *x.shape), device=device,
                                           dtype=x.dtype) for x in rows[0]]
            for dst, values in zip(self.images, zip(*rows)):
                dst[start:start + len(rows)].copy_(torch.stack(values))
        data.augment = self.augment

    def __iter__(self):
        for indices in self.indices:
            idx = indices.to(self.images[0].device)
            batch = [x.index_select(0, idx) for x in self.images]
            if self.augment:
                mask = (torch.rand(len(indices)) < .5).to(idx.device).view(-1, 1, 1, 1)
                batch = [torch.where(mask, x.flip(3), x) for x in batch]
            yield batch

