from pathlib import Path
from functools import lru_cache
import numpy as np
import cv2

from model.alphabet import CHARS


root = Path(__file__).resolve().parent
weights_path = root / 'plate.pth'


def contiguous_input(layer, inputs):

    return (inputs[0].contiguous(),)


@lru_cache(maxsize=1)
def load_model():

    import torch
    from model.LPRNet import build_lprnet

    torch.set_num_threads(1)

    model = build_lprnet(lpr_max_len=8, phase=False,
                         class_num=len(CHARS), dropout_rate=0)

    weights = torch.load(weights_path, map_location='cpu', weights_only=True)
    model.load_state_dict(weights)

    for layer in model.modules():

        if isinstance(layer, torch.nn.MaxPool3d):
            layer.register_forward_pre_hook(contiguous_input)

    return model.eval()


def decode(indices):

    text = ''
    previous = -1

    for i in indices:

        if i != previous and i != len(CHARS) - 1:
            text += CHARS[i]

        previous = i

    return text


def lpr_result(gray):

    import torch

    model = load_model()

    img = cv2.resize(gray, (94, 24))
    img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    img = (img.astype(np.float32) - 127.5) / 128

    img = np.ascontiguousarray(img.transpose(2, 0, 1))
    batch = torch.from_numpy(img).unsqueeze(0)

    with torch.inference_mode():

        output = model(batch)
        indices = output.argmax(dim=1)[0].tolist()

        values = output.softmax(dim=1).amax(dim=1)[0].tolist()

    scores = []
    previous = -1

    for i, value in zip(indices, values):

        if i != previous and i != len(CHARS) - 1:
            scores.append(value)

        previous = i

    return decode(indices), float(np.mean(scores)) if scores else 0.0


def predict(gray):

    return lpr_result(gray)[0]


def recognize_plate(img, engine, mode):

    from ocr_quality import select_reading

    if engine == 'PaddleOCR':
        from paddle_reader import paddle_result
        reader = paddle_result
    else:
        reader = lpr_result

    if mode == 'OCR + Preprocess':
        return select_reading(img, reader)

    return reader(img)[0]


def read_plate(img, engine, mode):

    if mode == 'Off':
        return 'OCR off'

    text = recognize_plate(img, engine, mode)

    return text or 'No reading'
