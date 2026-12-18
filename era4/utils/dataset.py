import numpy as np
from os import listdir
from os.path import join


def random_shift_events(events, max_shift=20, resolution=(180, 240)):
    H, W = resolution
    x_shift, y_shift = np.random.randint(-max_shift, max_shift+1, size=(2,))
    events[:,0] += x_shift
    events[:,1] += y_shift

    valid_events = (events[:,0] >= 0) & (events[:,0] < W) & (events[:,1] >= 0) & (events[:,1] < H)
    events = events[valid_events]

    return events

def random_flip_events_along_x(events, resolution=(180, 240), p=0.5):
    H, W = resolution
    if np.random.random() < p:
        events[:,0] = W - 1 - events[:,0]
    return events


class NCaltech101:
    """
    Generic folder dataset: root/<class name>/<sample>.npy, each file an [N, 4] array of
    events (x, y, t, p). Used for N-Cars as well (classes: background, cars).
    """
    def __init__(self, root, augmentation=False, resolution=(180, 240)):
        # [port] sorted(): os.listdir order is arbitrary, so without sorting the class ->
        # label mapping could differ between the training, validation and test folders.
        self.classes = sorted(listdir(root))
        # [added] (H, W) sensor resolution used by the augmentations (upstream hard-coded
        # N-Caltech101's 180 x 240; N-Cars is 100 x 120)
        self.resolution = resolution

        self.files = []
        self.labels = []

        self.augmentation = augmentation

        for i, c in enumerate(self.classes):
            new_files = [join(root, c, f) for f in sorted(listdir(join(root, c)))]
            self.files += new_files
            self.labels += [i] * len(new_files)

    def __len__(self):
        return len(self.files)

    def __getitem__(self, idx):
        """
        returns events and label, loading events from aedat
        :param idx:
        :return: x,y,t,p,  label
        """
        label = self.labels[idx]
        f = self.files[idx]
        events = np.load(f).astype(np.float32)

        if self.augmentation:
            events = random_shift_events(events, resolution=self.resolution)
            events = random_flip_events_along_x(events, resolution=self.resolution)

        return events, label
