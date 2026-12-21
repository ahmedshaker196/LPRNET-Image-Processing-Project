import pandas as pd
from data import root, read_pair
from filters import methods
from ocr import recognize_plate
from recognition import compare


def evaluate(engine, mode, group='test'):

    table = pd.read_csv(root / (group + '_labels.csv'), dtype=str)
    readings = []

    for file in table.Image:

        blur, sharp = read_pair(file)
        images = {'Original': blur}

        for name, function in methods.items():
            images[name] = function(blur)

        images['Sharp'] = sharp
        row = {}

        for name, img in images.items():
            row[name] = recognize_plate(img, engine, mode)

        readings.append(row)

    table = pd.concat([table, pd.DataFrame(readings)], axis=1)

    name = engine + '_' + mode.replace(' + ', '_')
    path = root / 'results' / (group + '_' + name + '.csv')
    table.to_csv(path, index=False, encoding='utf-8-sig')

    summary = compare(table)
    summary.insert(0, 'Engine', engine)
    summary.insert(1, 'Mode', mode)

    return summary


if __name__ == '__main__':

    results = []

    for engine in ['PaddleOCR', 'LPRNet']:

        for mode in ['OCR', 'OCR + Preprocess']:

            table = evaluate(engine, mode)
            results.append(table)
            print(table.round(2), flush=True)

    results = pd.concat(results, ignore_index=True)
    results.to_csv(root / 'results/preprocess_comparison.csv', index=False)
