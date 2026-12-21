import cv2
import numpy as np
import pandas as pd

from data import read_pair, get_names, root
from enhancement import clahe, gamma_correction, gaussian, unsharp
from restoration import wiener


cv2.setNumThreads(1)


def average(img):

    return cv2.blur(img, (7, 7))


def ssim(img, sharp):

    a = img.astype(np.float32)
    b = sharp.astype(np.float32)

    x = average(a)
    y = average(b)

    var1 = (average(a*a) - x*x) * 49/48
    var2 = (average(b*b) - y*y) * 49/48
    cov = (average(a*b) - x*y) * 49/48

    brightness = (2*x*y + 6.5025) / (x*x + y*y + 6.5025)
    structure = (2*cov + 58.5225) / (var1 + var2 + 58.5225)

    score = brightness * structure

    return score[3:-3, 3:-3].mean()


def compare(name, function, settings, pairs):

    rows = []

    for values in settings:

        scores = []

        for img, sharp in pairs:

            out = function(img, *values)
            scores.append(ssim(out, sharp))

        rows.append([name, str(values), np.mean(scores)])
        print(rows[-1], flush=True)

    table = pd.DataFrame(rows, columns=['Method', 'Parameters', 'SSIM'])
    table.to_csv(root / 'results' / (name + '_validation.csv'), index=False)

    return settings[table.SSIM.idxmax()]


if __name__ == '__main__':

    pairs = [read_pair(file) for file in get_names('validation')]

    settings = [[length, 0, k] for length in [19, 25, 29, 33] for k in [0.3, 0.6, 0.9]]
    length, angle, k = compare('Wiener', wiener, settings, pairs)

    angles = [[length, a, k] for a in [-25, -10, 0, 10, 25, 90]]
    compare('Angle', wiener, angles, pairs)

    compare('Gamma', gamma_correction, [[0.8], [0.9], [0.97]], pairs)
    compare('CLAHE', clahe, [[0.5], [1], [2]], pairs)
    compare('Unsharp', unsharp, [[0.15], [0.4], [0.8]], pairs)
