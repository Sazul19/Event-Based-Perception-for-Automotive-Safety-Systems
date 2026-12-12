import torch.nn as nn
from os.path import join, dirname, isfile
import torch
import torch.nn.functional as F
import numpy as np
from torchvision.models.resnet import resnet34, ResNet34_Weights
import tqdm

from .representations import EventHistogram, VoxelGrid

# The three input representations compared in this project (see --representation in main.py)
REPRESENTATIONS = ("histogram", "voxel", "est")


class ValueLayer(nn.Module):
    def __init__(self, mlp_layers, activation=nn.ReLU(), num_channels=9):
        assert mlp_layers[-1] == 1, "Last layer of the mlp must have 1 input channel."
        assert mlp_layers[0] == 1, "First layer of the mlp must have 1 output channel"

        nn.Module.__init__(self)
        self.mlp = nn.ModuleList()
        self.activation = activation

        # create mlp
        in_channels = 1
        for out_channels in mlp_layers[1:]:
            self.mlp.append(nn.Linear(in_channels, out_channels))
            in_channels = out_channels

        # init with trilinear kernel
        path = join(dirname(__file__), "quantization_layer_init", "trilinear_init.pth")
        if isfile(path):
            # [port] weights_only=True: this file only holds tensors; safe loading, and the
            # default since PyTorch 2.6
            state_dict = torch.load(path, weights_only=True)
            self.load_state_dict(state_dict)
        else:
            self.init_kernel(num_channels)

    def forward(self, x):
        # create sample of batchsize 1 and input channels 1
        x = x[None,...,None]

        # apply mlp convolution
        for i in range(len(self.mlp[:-1])):
            x = self.activation(self.mlp[i](x))

        x = self.mlp[-1](x)
        x = x.squeeze()

        return x

    def init_kernel(self, num_channels):
        ts = torch.zeros((1, 2000))
        optim = torch.optim.Adam(self.parameters(), lr=1e-2)

        torch.manual_seed(1)

        for _ in tqdm.tqdm(range(1000)):  # converges in a reasonable time
            optim.zero_grad()

            ts.uniform_(-1, 1)

            # gt
            gt_values = self.trilinear_kernel(ts, num_channels)

            # pred
            values = self.forward(ts)

            # optimize
            loss = (values - gt_values).pow(2).sum()

            loss.backward()
            optim.step()


    def trilinear_kernel(self, ts, num_channels):
        gt_values = torch.zeros_like(ts)

        gt_values[ts > 0] = (1 - (num_channels-1) * ts)[ts > 0]
        gt_values[ts < 0] = ((num_channels-1) * ts + 1)[ts < 0]

        gt_values[ts < -1.0 / (num_channels-1)] = 0
        gt_values[ts > 1.0 / (num_channels-1)] = 0

        return gt_values


class QuantizationLayer(nn.Module):
    def __init__(self, dim,
                 mlp_layers=[1, 100, 100, 1],
                 activation=nn.LeakyReLU(negative_slope=0.1)):
        nn.Module.__init__(self)
        self.value_layer = ValueLayer(mlp_layers,
                                      activation=activation,
                                      num_channels=dim[0])
        self.dim = dim

    def forward(self, events, batch_size=None):
        # points is a list, since events can have any size
        # [port] batch_size can be passed explicitly: reading it from the last event is wrong
        # when the last sample of the batch has no events (possible after random shifts)
        B = batch_size if batch_size is not None else int((1+events[-1,-1]).item())
        num_voxels = int(2 * np.prod(self.dim) * B)
        # [port] events.new_full instead of events[0].new_full (same dtype/device), which also
        # works if the batch contains no events at all
        vox = events.new_full([num_voxels,], fill_value=0)
        C, H, W = self.dim

        # get values for each channel
        x, y, t, p, b = events.t()

        # normalizing timestamps
        for bi in range(B):
            # [port] skip samples without events (.max() of an empty tensor raises an error) and
            # avoid 0/0 if all events of a sample have t == 0; otherwise identical to upstream:
            # t[events[:,-1] == bi] /= t[events[:,-1] == bi].max()
            mask = events[:,-1] == bi
            t_b = t[mask]
            if len(t_b) > 0:
                t[mask] = t_b / t_b.max().clamp(min=1e-12)

        p = (p+1)/2  # maps polarity to 0, 1

        idx_before_bins = x \
                          + W * y \
                          + 0 \
                          + W * H * C * p \
                          + W * H * C * 2 * b

        for i_bin in range(C):
            values = t * self.value_layer.forward(t-i_bin/(C-1))

            # draw in voxel grid
            idx = idx_before_bins + W * H * i_bin
            vox.put_(idx.long(), values, accumulate=True)

        vox = vox.view(-1, 2, C, H, W)
        vox = torch.cat([vox[:, 0, ...], vox[:, 1, ...]], 1)

        return vox


class Classifier(nn.Module):
    def __init__(self,
                 voxel_dimension=(9,180,240),  # dimension of voxel will be C x 2 x H x W
                 crop_dimension=(224, 224),  # dimension of crop before it goes into classifier
                 num_classes=101,
                 mlp_layers=[1, 30, 30, 1],
                 activation=nn.LeakyReLU(negative_slope=0.1),
                 pretrained=True,
                 representation="est"):  # [added] one of REPRESENTATIONS

        nn.Module.__init__(self)
        assert representation in REPRESENTATIONS, f"unknown representation {representation}"
        self.representation = representation

        # [added] choose the event -> grid conversion. The attribute keeps the upstream name
        # `quantization_layer` for all three, so forward() and checkpoints are unchanged.
        if representation == "est":
            # learnable Event Spike Tensor (upstream): C x 2 x H x W  -> 2C input channels
            self.quantization_layer = QuantizationLayer(voxel_dimension, mlp_layers, activation)
            input_channels = 2*voxel_dimension[0]
        elif representation == "voxel":
            # fixed voxel grid (Zhu et al. 2019): C x H x W -> C input channels
            self.quantization_layer = VoxelGrid(voxel_dimension)
            input_channels = voxel_dimension[0]
        else:  # "histogram"
            # fixed per-polarity event counts: 2 x H x W -> 2 input channels
            self.quantization_layer = EventHistogram(voxel_dimension[1:])
            input_channels = 2

        # [port] torchvision >= 0.13 replaced `pretrained=True` by `weights=...`.
        # IMAGENET1K_V1 are the same ImageNet weights that `pretrained=True` loaded.
        self.classifier = resnet34(weights=ResNet34_Weights.IMAGENET1K_V1 if pretrained else None)

        self.crop_dimension = crop_dimension

        # replace fc layer and first convolutional layer
        # (identical for all representations except for the number of input channels)
        self.classifier.conv1 = nn.Conv2d(input_channels, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.classifier.fc = nn.Linear(self.classifier.fc.in_features, num_classes)

    def crop_and_resize_to_resolution(self, x, output_resolution=(224, 224)):
        B, C, H, W = x.shape
        if H > W:
            h = H // 2
            x = x[:, :, h - W // 2:h + W // 2, :]
        else:
            h = W // 2
            x = x[:, :, :, h - H // 2:h + H // 2]

        x = F.interpolate(x, size=output_resolution)

        return x

    def forward(self, x, batch_size=None):
        # [port] batch_size (number of samples) is passed on to the representation layer
        vox = self.quantization_layer.forward(x, batch_size)
        vox_cropped = self.crop_and_resize_to_resolution(vox, self.crop_dimension)
        pred = self.classifier.forward(vox_cropped)
        return pred, vox


