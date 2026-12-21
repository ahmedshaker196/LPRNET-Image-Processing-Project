import cv2
import numpy as np
import re

from model.alphabet import CHARS


pattern = '[' + ''.join(CHARS[:31]) + '][A-Z][A-Z0-9]{5,6}'


def detail(img):

    small = cv2.resize(img, (112, 48), interpolation=cv2.INTER_AREA)
    small = small.astype(np.float32)

    edges = np.abs(np.diff(small, axis=1))

    return edges.mean() / max(small.std(), 5)


def complete(text):

    return re.fullmatch(pattern, text) is not None


def rank(result):

    text, score = result

    length = min(len(text), 7) / 7

    if len(text) > 8:
        length = 0.5

    return score * length + 0.15 * complete(text)


def select_reading(img, reader):

    from plate_restore import restore

    raw = reader(img)

    if detail(img) >= 0.13 or (complete(raw[0]) and raw[1] >= 0.95):
        return raw[0]

    restored = restore(img)
    second = reader(restored)

    return max([raw, second], key=rank)[0]
