import cv2
import numpy as np
import torch
from torch import nn
from pathlib import Path
from functools import lru_cache


def make_network():

    layers = [nn.PixelUnshuffle(4), nn.Conv2d(16, 64, 3, padding=1), nn.ReLU()]

    for i in range(8):

        layers.append(nn.Conv2d(64, 64, 3, padding=1, bias=False))
        layers.append(nn.BatchNorm2d(64))
        layers.append(nn.ReLU())

    layers.append(nn.Conv2d(64, 16, 3, padding=1))
    layers.append(nn.PixelShuffle(4))

    return nn.Sequential(*layers)


def normalize(img):

    img = cv2.resize(img, (112, 48), interpolation=cv2.INTER_AREA)
    img = img.astype(np.float32)

    return (img - img.mean()) / max(img.std(), 5)


@lru_cache(maxsize=1)
def load_network():

    torch.set_num_threads(1)
    path = Path(__file__).resolve().parent / 'model/restore.pt'

    net = make_network()
    net.load_state_dict(torch.load(path, map_location='cpu', weights_only=True))

    return net.eval()


def restore(img):

    net = load_network()
    x = torch.from_numpy(normalize(img))

    with torch.inference_mode():
        out = net(x[None, None])[0, 0].numpy()

    return np.clip(out * 55 + 110, 0, 255).astype(np.uint8)
