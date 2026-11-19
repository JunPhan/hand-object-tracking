"""
reid_model.py — what a person looks like, as a vector: the same person seen by
another camera (or by the same camera after a while) gets a vector close to
this one.

OSNet-AIN (Zhou et al., "Omni-Scale Feature Learning for Person
Re-Identification", ICCV 2019, and "Learning Generalisable Omni-Scale
Representations for Person Re-Identification", TPAMI 2021), trained on
MSMT17 + DukeMTMC + CUHK03 by torchreid (MIT). The AIN variant, with instance
normalisation in the early blocks, is the one meant for cameras it was never
trained on, like the lab's. Four widths: x0_25 (default, 1 MB: the GPU is
busy with the hand model) and up to x1_0 (9 MB), which tells apart people
dressed alike (the lab: white T-shirts) a little better (--reid-model). The architecture below is
torchreid's osnet_ain_x* (MIT), written out so torchreid is not needed; the
weights load strictly, so a mismatch fails loudly.

    crop of a person (BGR) -> 256x128 -> 512-d, L2-normalised
    distance = 1 - cosine: about 0.1-0.35 for the same person, 0.4+ for others
"""

import os
import threading

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from tracking.item_models import MODEL_DIR, _fetch_checked, _sha256

# width -> (channels per stage, SHA-256 of osnet_ain_<width>.pt)
VARIANTS = {
    "x0_25": ((16, 64, 96, 128), "ce171fe160b3608f5e4c19489774991419be965b1d6f4bdccc4b4cfd2ef95347"),
    "x0_5": ((32, 128, 192, 256), "510bcebae21bd0c0fcc7df388e97d2f687a9ee4befa4394d6fb1fb19aac0bce2"),
    "x0_75": ((48, 192, 288, 384), "57b31d7f806edac586540e08e98c589f0010ad7876dacf4af013deaa284dd26d"),
    "x1_0": ((64, 256, 384, 512), "34c24e98b6b70c8b62480f846fd0d581aa2fd1535bc0276aecf1f10430b731d1"),
}
DEFAULT = "x0_25"
URL = "https://huggingface.co/LibreYOLO/LibreReID-osnet/resolve/main/osnet_ain_{}.pt"
SIZE = (128, 256)                                   # w, h
MEAN = np.array([0.485, 0.456, 0.406], np.float32)  # ImageNet, RGB
STD = np.array([0.229, 0.224, 0.225], np.float32)


# --------------------------------------------------------------------------
# OSNet-AIN (torchreid/models/osnet_ain.py, MIT)
# --------------------------------------------------------------------------
class ConvLayer(nn.Module):
    def __init__(self, cin, cout, k, stride=1, padding=0, IN=False):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, k, stride=stride, padding=padding, bias=False)
        self.bn = nn.InstanceNorm2d(cout, affine=True) if IN else nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Conv1x1(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv(x)))


class Conv1x1Linear(nn.Module):
    def __init__(self, cin, cout, bn=True):
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 1, bias=False)
        self.bn = nn.BatchNorm2d(cout) if bn else None

    def forward(self, x):
        x = self.conv(x)
        return self.bn(x) if self.bn is not None else x


class LightConv3x3(nn.Module):
    def __init__(self, cin, cout):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 1, bias=False)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False, groups=cout)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x):
        return F.relu(self.bn(self.conv2(self.conv1(x))))


class LightConvStream(nn.Module):
    def __init__(self, cin, cout, depth):
        super().__init__()
        self.layers = nn.Sequential(LightConv3x3(cin, cout), *[LightConv3x3(cout, cout) for _ in range(depth - 1)])

    def forward(self, x):
        return self.layers(x)


class ChannelGate(nn.Module):
    def __init__(self, c, reduction=16):
        super().__init__()
        self.fc1 = nn.Conv2d(c, c // reduction, 1, bias=True)
        self.fc2 = nn.Conv2d(c // reduction, c, 1, bias=True)

    def forward(self, x):
        g = F.adaptive_avg_pool2d(x, 1)
        return x * torch.sigmoid(self.fc2(F.relu(self.fc1(g))))


class OSBlock(nn.Module):
    def __init__(self, cin, cout, IN=False, reduction=4, T=4):
        super().__init__()
        mid = cout // reduction
        self.conv1 = Conv1x1(cin, mid)
        self.conv2 = nn.ModuleList([LightConvStream(mid, mid, t) for t in range(1, T + 1)])
        self.gate = ChannelGate(mid)
        self.conv3 = Conv1x1Linear(mid, cout, bn=not IN)
        self.downsample = Conv1x1Linear(cin, cout) if cin != cout else None
        self.IN = nn.InstanceNorm2d(cout, affine=True) if IN else None

    def forward(self, x):
        x1 = self.conv1(x)
        x2 = sum(self.gate(s(x1)) for s in self.conv2)
        x3 = self.conv3(x2)
        if self.IN is not None:
            x3 = self.IN(x3)
        return F.relu(x3 + (self.downsample(x) if self.downsample is not None else x))


class OSNetAIN(nn.Module):
    # osnet_ain_x*: per stage (OSBlockINin = IN, OSBlock = plain), the same at every width
    BLOCKS = ((True, True), (False, True), (True, False))

    def __init__(self, channels, feature_dim=512):
        super().__init__()
        c = channels
        self.conv1 = ConvLayer(3, c[0], 7, stride=2, padding=3, IN=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.conv2 = self._stage(self.BLOCKS[0], c[0], c[1])
        self.pool2 = nn.Sequential(Conv1x1(c[1], c[1]), nn.AvgPool2d(2, stride=2))
        self.conv3 = self._stage(self.BLOCKS[1], c[1], c[2])
        self.pool3 = nn.Sequential(Conv1x1(c[2], c[2]), nn.AvgPool2d(2, stride=2))
        self.conv4 = self._stage(self.BLOCKS[2], c[2], c[3])
        self.conv5 = Conv1x1(c[3], c[3])
        self.fc = nn.Sequential(nn.Linear(c[3], feature_dim), nn.BatchNorm1d(feature_dim), nn.ReLU())

    @staticmethod
    def _stage(ins, cin, cout):
        return nn.Sequential(*[OSBlock(cin if i == 0 else cout, cout, IN=IN) for i, IN in enumerate(ins)])

    def forward(self, x):
        x = self.maxpool(self.conv1(x))
        x = self.pool2(self.conv2(x))
        x = self.pool3(self.conv3(x))
        x = self.conv5(self.conv4(x))
        return self.fc(F.adaptive_avg_pool2d(x, 1).flatten(1))


# --------------------------------------------------------------------------
class ReID:
    """The model, loaded on first use, shared by every camera (one lock)."""

    def __init__(self, model_dir=MODEL_DIR, device="cuda:0", variant=DEFAULT):
        self.variant = variant
        self.channels, self.sha256 = VARIANTS[variant]
        self.path = os.path.join(os.path.abspath(model_dir), f"osnet_ain_{variant}.pt")
        self.device = torch.device(device if torch.cuda.is_available() or "cuda" not in str(device) else "cpu")
        self.net = None
        self.error = None
        self.lock = threading.Lock()

    def ready(self):
        """Load (downloading the weights if missing) -> True, or False with self.error said once."""
        with self.lock:
            if self.net is None and self.error is None:
                try:
                    self._load()
                except Exception as e:  # noqa: BLE001  without it, people keep one id per camera
                    self.error = str(e)
                    print(f"[reid] not available, ids are per camera: {e}")
            return self.net is not None

    def _load(self):
        if not os.path.isfile(self.path):
            print(f"[reid] downloading {os.path.basename(self.path)} ...")
            os.makedirs(os.path.dirname(self.path), exist_ok=True)
            _fetch_checked(URL.format(self.variant), self.path, self.sha256)
        elif _sha256(self.path) != self.sha256:
            raise ValueError(f"{self.path}: not the expected weights (SHA-256 differs)")
        net = OSNetAIN(self.channels)
        net.load_state_dict(torch.load(self.path, map_location="cpu", weights_only=True), strict=True)
        self.net = net.eval().to(self.device)
        self.embed([np.zeros((SIZE[1], SIZE[0], 3), np.uint8)])    # warm up

    @staticmethod
    def prepare(crop_bgr):
        """A person's crop (BGR, any size) -> the model's input size (RGB, uint8).
        Cheap; done on the camera's thread so the frame is not kept."""
        return cv2.cvtColor(cv2.resize(crop_bgr, SIZE, interpolation=cv2.INTER_LINEAR), cv2.COLOR_BGR2RGB)

    def embed(self, crops):
        """[256x128 RGB uint8 (prepare)] -> (N, 512) float32, L2-normalised."""
        if not crops:
            return np.zeros((0, 512), np.float32)
        x = (np.stack(crops).astype(np.float32) / 255.0 - MEAN) / STD
        x = torch.from_numpy(x.transpose(0, 3, 1, 2)).to(self.device)
        with torch.inference_mode():
            f = F.normalize(self.net(x), dim=1)
        return f.float().cpu().numpy()


_shared = {}
_shared_lock = threading.Lock()


def shared(device="cuda:0", model_dir=MODEL_DIR, variant=DEFAULT):
    key = (os.path.abspath(model_dir), str(device), variant)
    with _shared_lock:
        if key not in _shared:
            _shared[key] = ReID(model_dir, device, variant)
        return _shared[key]


def fetch(model_dir=MODEL_DIR, variant=DEFAULT):
    """Download the weights (for a machine that will run without internet). -> True when present."""
    path = os.path.join(model_dir, f"osnet_ain_{variant}.pt")
    if not os.path.isfile(path):
        os.makedirs(model_dir, exist_ok=True)
        _fetch_checked(URL.format(variant), path, VARIANTS[variant][1])
    return os.path.isfile(path)
