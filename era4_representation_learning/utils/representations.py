"""
Fixed (non-learnable) event representations used as baselines for the learnable
Event Spike Tensor (EST, utils/models.py::QuantizationLayer).

All representations share the same interface as the upstream QuantizationLayer:

    input : events, a float tensor of shape [N, 5] with columns (x, y, t, p, b)
              x, y : integer pixel coordinates (stored as float)
              t    : timestamp (any unit; normalised per sample below)
              p    : polarity in {-1, +1}
              b    : index of the sample inside the batch (0 .. B-1), added by
                     utils/loader.py::collate_events
    output: a dense tensor of shape [B, C_out, H, W]

Neither module has trainable parameters, so for these two representations the only
learnable part of the pipeline is the ResNet-34 classifier ("Era 3" setting).
"""
import torch
import torch.nn as nn


def _batch_size(events, batch_size=None):
    # Number of samples B. Pass it explicitly when known: the fallback (same convention as
    # upstream) reads the batch index of the last event, which is wrong if the last sample
    # of the batch has no events.
    if batch_size is not None:
        return batch_size
    return int((1 + events[-1, -1]).item())


class EventHistogram(nn.Module):
    """
    "Two-channel image" / event histogram (Maqueda et al., CVPR 2018):
    for every pixel, count the positive and the negative events separately.

    Output channels: [negative counts, positive counts] -> C_out = 2.
    (Same polarity ordering as the upstream EST, where polarity -1 comes first.)
    """

    def __init__(self, dim):
        """dim = (H, W), the sensor resolution."""
        super().__init__()
        self.dim = dim
        self.num_channels = 2

    def forward(self, events, batch_size=None):
        H, W = self.dim
        B = _batch_size(events, batch_size)
        x, y, t, p, b = events.t()

        p01 = (p + 1) / 2  # polarity -1/+1 -> channel 0/1

        # flat index into a [B, 2, H, W] tensor
        idx = x + W * y + W * H * p01 + W * H * 2 * b

        hist = events.new_zeros(B * 2 * H * W)
        # every event adds 1 to its (pixel, polarity) cell
        hist.put_(idx.long(), torch.ones_like(x), accumulate=True)

        return hist.view(B, 2, H, W)


class VoxelGrid(nn.Module):
    """
    Voxel grid of Zhu et al., "Unsupervised Event-based Learning of Optical Flow,
    Depth, and Egomotion", CVPR 2019 (eq. 2):

        V(x, y, t_n) = sum_i  p_i * k(x - x_i) * k(y - y_i) * k(t_n - t*_i)
        t*_i = (C - 1) * (t_i - t_first) / (t_last - t_first)
        k(a) = max(0, 1 - |a|)

    Event coordinates are already integer pixels, so the spatial part of this
    "bilinear" kernel is 1 at the event's pixel and 0 elsewhere. What remains is
    linear interpolation in time: each event's polarity is split between the two
    nearest of the C time bins, weighted by how close it is to each.

    Polarities are summed (signed) into the same bins, as in Zhu et al. and the
    "Voxel Grid" baseline of Gehrig et al. -> C_out = C (= 9 here).
    """

    def __init__(self, dim):
        """dim = (C, H, W): number of time bins and the sensor resolution."""
        super().__init__()
        self.dim = dim
        self.num_channels = dim[0]

    def forward(self, events, batch_size=None):
        C, H, W = self.dim
        B = _batch_size(events, batch_size)
        x, y, t, p, b = events.t()
        b_long = b.long()

        # --- per-sample timestamp normalisation to [0, C-1] (no in-place change of `events`)
        t_first = torch.full((B,), float("inf"), device=t.device, dtype=t.dtype)
        t_last = torch.full((B,), float("-inf"), device=t.device, dtype=t.dtype)
        t_first = t_first.scatter_reduce(0, b_long, t, reduce="amin")
        t_last = t_last.scatter_reduce(0, b_long, t, reduce="amax")
        duration = t_last - t_first
        duration = torch.where(duration > 0, duration, torch.ones_like(duration))  # guard /0

        t_star = (C - 1) * (t - t_first[b_long]) / duration[b_long]

        # --- linear interpolation between the two neighbouring bins
        left_bin = t_star.floor()
        w_right = t_star - left_bin  # distance to the left bin  -> weight of right bin
        w_left = 1.0 - w_right

        voxel = events.new_zeros(B * C * H * W)
        idx_base = x + W * y + W * H * C * b  # flat index of (b, bin=0, y, x)

        # left neighbour (always inside [0, C-1])
        voxel.put_((idx_base + W * H * left_bin).long(), p * w_left, accumulate=True)

        # right neighbour (does not exist for events with t_star == C-1, whose weight is 0 anyway)
        right_bin = left_bin + 1
        valid = right_bin <= C - 1
        voxel.put_((idx_base + W * H * right_bin)[valid].long(), (p * w_right)[valid], accumulate=True)

        return voxel.view(B, C, H, W)
