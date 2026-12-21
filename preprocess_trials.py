import pandas as pd
import cv2

from data import read_pair, root
from filters import combined_filter
from enhancement import unsharp, clahe, gamma_correction, histogram_equalization
from ocr import predict
from paddle_reader import paddle_read
from recognition import compare


options = {
    'OCR': lambda img: img,
    'Unsharp': lambda img: unsharp(img, 2),
    'CLAHE': lambda img: clahe(img, 3),
    'Gamma': lambda img: gamma_correction(img, 0.65),
    'Histogram': histogram_equalization,
    'CLAHE + Unsharp': lambda img: unsharp(clahe(img, 3), 2)
}


if __name__ == '__main__':

    cv2.setNumThreads(1)
    labels = pd.read_csv(root / 'validation_labels.csv')

    original = [read_pair(file)[0] for file in labels.Image]
    filtered = [combined_filter(img) for img in original]
    rows = []

    for engine, reader in [('PaddleOCR', paddle_read), ('LPRNet', predict)]:

        for name, prepare in options.items():

            table = labels.copy()
            table['Original'] = [reader(prepare(img)) for img in original]
            table['Combined'] = [reader(prepare(img)) for img in filtered]

            scores = compare(table)
            rows.append([engine, name, *scores.CER, scores.CER.mean()])
            print(rows[-1], flush=True)

    columns = ['Engine', 'Preparation', 'Original CER', 'Combined CER', 'Mean CER']
    results = pd.DataFrame(rows, columns=columns)
    results.to_csv(root / 'results/validation_preprocess.csv', index=False)
