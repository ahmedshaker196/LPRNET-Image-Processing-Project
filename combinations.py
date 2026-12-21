import cv2
import numpy as np
from enhancement import gaussian, unsharp, clahe
from restoration import wiener


def mix(a, b, weight):

    return cv2.addWeighted(a, 1 - weight, b, weight, 0)


def combine(img, values, option):

    out = wiener(img, *values)

    if option == 'Light smoothing':
        return mix(out, gaussian(out), 0.35)

    if option == 'Smooth then CLAHE':
        return mix(gaussian(out), clahe(img, 0.5), 0.05)

    if option == 'CLAHE then Wiener':
        first = mix(img, clahe(img, 0.5), 0.15)
        return wiener(first, *values)

    if option == 'Wiener then CLAHE':
        return mix(out, clahe(out, 0.5), 0.15)

    if option == 'Unsharp':
        return unsharp(out, 0.25)

    if option == 'Stronger edges':
        return unsharp(out, 0.8)

    if option == 'No smoothing':
        return mix(out, clahe(img, 0.5), 0.05)

    raise ValueError(option)
