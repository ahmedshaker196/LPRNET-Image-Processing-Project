import json
from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2


folder = Path(__file__).resolve().parent / 'model'


@lru_cache(maxsize=2)
def load_paddle(version):

    import onnxruntime as ort

    options = ort.SessionOptions()
    options.intra_op_num_threads = 1

    path = folder / (version + '.onnx')
    session = ort.InferenceSession(str(path), options, providers=['CPUExecutionProvider'])

    metadata = session.get_modelmeta().custom_metadata_map

    if 'dict_json' in metadata:
        characters = json.loads(metadata['dict_json'])
    else:
        characters = metadata['character'].splitlines()

    alphabet = [''] + characters + [' ']

    return session, alphabet


def paddle_result(img, version='pp4', width=None):

    session, alphabet = load_paddle(version)

    h, w = img.shape
    if width is None:
        width = min(320, int(np.ceil(48 * w / h)))

    resized = cv2.resize(img, (width, 48))
    resized = resized.astype(np.float32) / 127.5 - 1

    batch = np.zeros((1, 3, 48, 320), dtype=np.float32)
    batch[0, :, :, :width] = resized

    name = session.get_inputs()[0].name
    output = session.run(None, {name: batch})[0]

    if output.shape[-1] != len(alphabet):
        raise ValueError('The alphabet does not match the OCR model')

    indices = output[0].argmax(axis=1)
    text = ''
    previous = 0

    scores = []

    for row, i in zip(output[0], indices):

        if i != 0 and i != previous and alphabet[i].isalnum():
            text += alphabet[i]
            scores.append(row[i])

        previous = i

    return text.upper(), float(np.mean(scores)) if scores else 0.0


def paddle_read(img, version='pp4', width=None):

    return paddle_result(img, version, width)[0]
