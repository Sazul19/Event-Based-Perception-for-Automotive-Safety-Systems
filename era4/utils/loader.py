import torch
import numpy as np

from torch.utils.data.dataloader import default_collate


class Loader:
    def __init__(self, dataset, flags, device, shuffle=True, seed=None):
        self.device = device

        # [added] dedicated random generator. It drives both the shuffling order and the
        # per-worker numpy seeds (hence the augmentations). Because it is independent of the
        # global RNG (which model initialisation consumes differently for each
        # representation), all three representations see exactly the same sequence of
        # training batches and augmentations for a given seed.
        self.generator = None
        if seed is not None:
            self.generator = torch.Generator()
            self.generator.manual_seed(seed)

        if shuffle:
            split_indices = list(range(len(dataset)))
            sampler = torch.utils.data.sampler.SubsetRandomSampler(split_indices, generator=self.generator)
        else:
            # [added] fixed order for validation / testing
            sampler = torch.utils.data.sampler.SequentialSampler(dataset)

        self.loader = torch.utils.data.DataLoader(dataset, batch_size=flags.batch_size, sampler=sampler,
                                             num_workers=flags.num_workers, pin_memory=flags.pin_memory,
                                             collate_fn=collate_events, generator=self.generator)

    def __iter__(self):
        for data in self.loader:
            data = [d.to(self.device) for d in data]
            yield data

    def __len__(self):
        return len(self.loader)


def collate_events(data):
    labels = []
    events = []
    for i, d in enumerate(data):
        labels.append(d[1])
        ev = np.concatenate([d[0], i*np.ones((len(d[0]),1), dtype=np.float32)],1)
        events.append(ev)
    events = torch.from_numpy(np.concatenate(events,0))
    labels = default_collate(labels)
    return events, labels
