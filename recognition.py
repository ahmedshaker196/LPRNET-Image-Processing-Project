import pandas as pd
from data import root, read_pair
from ocr import predict


def edit_distance(a, b):

    row = list(range(len(b) + 1))

    for i, x in enumerate(a, 1):

        previous = row
        row = [i]

        for j, y in enumerate(b, 1):

            change = previous[j-1] + (x != y)
            row.append(min(previous[j] + 1, row[j-1] + 1, change))

    return row[-1]


def compare(table):

    rows = []
    total = table.Text.str.len().sum()

    for method in table.columns[2:]:

        matches = (table.Text == table[method]).sum()
        errors = 0

        for text, reading in zip(table.Text, table[method]):
            errors += edit_distance(text, reading)

        accuracy = 100 * matches / len(table)
        cer = 100 * errors / total

        rows.append([method, len(table), matches, accuracy, cer])

    return pd.DataFrame(rows, columns=['Method', 'Images', 'Matches', 'Accuracy', 'CER'])


def recognize(group, functions):

    table = pd.read_csv(root / (group + '_labels.csv'), dtype=str)
    rows = []

    for name in table.Image:

        blur, sharp = read_pair(name)
        readings = {'Original': predict(blur)}

        for method, function in functions.items():

            out = function(blur)
            readings[method] = predict(out)

        readings['Sharp'] = predict(sharp)
        rows.append(readings)

    table = pd.concat([table, pd.DataFrame(rows)], axis=1)

    folder = root / 'results'
    table.to_csv(folder / (group + '_readings.csv'), index=False, encoding='utf-8-sig')

    summary = compare(table)
    summary.to_csv(folder / (group + '_ocr.csv'), index=False)

    return summary


if __name__ == '__main__':

    from filters import methods
    from enhancement import unsharp

    methods = methods.copy()
    methods['OCR unsharp'] = lambda img: unsharp(methods['Combined'](img), 2)

    print(recognize('test', methods))
