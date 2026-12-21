import pandas as pd

from data import root, read_pair
from filters import combined_filter
from recognition import compare
from ocr import predict
from paddle_reader import paddle_read


def run_engine(group, name, reader):

    table = pd.read_csv(root / (group + '_labels.csv'), dtype=str)
    readings = []

    for file in table.Image:

        blur, sharp = read_pair(file)
        enhanced = combined_filter(blur)

        readings.append([reader(blur), reader(enhanced), reader(sharp)])

    table[['Original', 'Combined', 'Sharp']] = readings

    path = root / 'results' / (group + '_' + name + '.csv')
    table.to_csv(path, index=False, encoding='utf-8-sig')

    summary = compare(table)
    summary.insert(0, 'Engine', name)

    return summary


if __name__ == '__main__':

    results = []

    for name, reader in [('LPRNet', predict), ('PaddleOCR', paddle_read)]:

        table = run_engine('test', name, reader)
        results.append(table)

    results = pd.concat(results, ignore_index=True)
    results.to_csv(root / 'results/engine_comparison.csv', index=False)

    print(results.round(2))
