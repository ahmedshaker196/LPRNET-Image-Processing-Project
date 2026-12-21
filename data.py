from pathlib import Path
import cv2
import numpy as np
import pandas as pd


root = Path(__file__).resolve().parent
dataset = root / 'dataset'

if not dataset.is_dir():
    dataset = root.parent / 'dataset'


def read_gray(path):

    img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)

    if img is None:
        raise ValueError(f'Cannot read {path}')

    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)

    return gray


def read_pair(name):

    blur = read_gray(dataset / 'blur' / name)
    sharp = read_gray(dataset / 'sharp' / name)

    if blur.shape != sharp.shape:
        raise ValueError(f'Different sizes for {name}')

    return blur, sharp


def get_names(group):

    table = pd.read_csv(root / 'split.csv')
    names = table.loc[table.Group == group, 'Image']

    return names.tolist()
