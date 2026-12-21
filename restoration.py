import numpy as np
import cv2
from scipy.fft import rfft2, irfft2
from functools import lru_cache


@lru_cache(maxsize=64)
def wiener_mask(h, w, length, angle, k):

    psf = np.zeros((h, w), dtype=np.float32)

    radius = length // 2
    theta = np.deg2rad(angle)

    dx = round(radius * np.cos(theta))
    dy = round(radius * np.sin(theta))

    x = w // 2
    y = h // 2

    cv2.line(psf, (x - dx, y - dy), (x + dx, y + dy), 1, 1)
    psf = psf / psf.sum()

    H = rfft2(np.fft.ifftshift(psf))

    return (1 + k) * np.conj(H) / (np.abs(H) ** 2 + k)


def wiener(img, length, angle, k):

    border = 25
    padded = np.pad(img.astype(np.float32), border, mode='reflect')

    h, w = padded.shape

    G = rfft2(padded)
    mask = wiener_mask(h, w, length, angle, k)

    out = irfft2(G * mask, s=(h, w))
    out = out[border:-border, border:-border]

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


