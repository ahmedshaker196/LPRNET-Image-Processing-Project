import numpy as np
import cv2


def histogram_equalization(img):

    hist = np.bincount(img.ravel(), minlength=256)
    cdf = np.cumsum(hist)
    first = cdf[cdf > 0][0]

    if first == img.size:
        return img.copy()

    values = 255 * (cdf - first) / (img.size - first)
    out = values[img]

    return np.round(out).astype(np.uint8)


def clahe(img, limit):

    filter1 = cv2.createCLAHE(clipLimit=limit, tileGridSize=(8, 8))
    out = filter1.apply(img)

    return out


def gamma_correction(img, gamma):

    img = img / 255.0
    out = 255 * img ** gamma

    return np.round(out).astype(np.uint8)


def unsharp(img, amount):

    smooth = cv2.GaussianBlur(img, (0, 0), 2)
    mask = img.astype(float) - smooth

    out = img + amount * mask

    return np.clip(np.round(out), 0, 255).astype(np.uint8)


def gaussian(img):

    return cv2.GaussianBlur(img, (3, 3), 0)


def median(img):

    return cv2.medianBlur(img, 3)


