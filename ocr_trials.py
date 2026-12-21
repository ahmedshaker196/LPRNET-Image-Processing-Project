from recognition import compare
from data import read_pair, root
from ocr import predict
from enhancement import clahe, unsharp, histogram_equalization
from restoration import wiener
from combinations import combine
import pandas as pd


def prepare(img, option):

    if option == 'Unsharp':
        return unsharp(img, 2)

    if option == 'Histogram':
        return histogram_equalization(img)

    if option == 'CLAHE':
        return clahe(img, 3)

    if option == 'Low K':
        return wiener(img, 29, 10, 0.02)

    if option == 'Horizontal':
        return wiener(img, 29, 0, 0.01)

    return img


if __name__ == '__main__':

    names = ['None', 'Unsharp', 'Histogram', 'CLAHE', 'Low K', 'Horizontal']
    table = pd.read_csv(root / 'validation_labels.csv')

    for name in names:

        readings = []

        for file in table.Image:

            img, sharp = read_pair(file)
            out = combine(img, [29, 10, 0.3], 'CLAHE then Wiener')
            readings.append(predict(prepare(out, name)))

        table[name] = readings

    summary = compare(table)
    print(summary)
    summary.to_csv(root / 'results/ocr_preparation.csv', index=False)
