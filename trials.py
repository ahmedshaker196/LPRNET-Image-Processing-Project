from data import get_names, read_pair, root
from combinations import combine
from search import ssim
from restoration import wiener
from recognition import recognize

from functools import partial
import pandas as pd
import numpy as np
import ast


results = pd.read_csv(root / 'results/Refined_validation.csv')
best = results.loc[results.SSIM.idxmax(), 'Parameters']
values = ast.literal_eval(best)

options = ['Light smoothing', 'Smooth then CLAHE', 'CLAHE then Wiener',
           'Wiener then CLAHE', 'Unsharp', 'Stronger edges', 'No smoothing']

pairs = [read_pair(name) for name in get_names('validation')]
rows = []
functions = {'Wiener': lambda img: wiener(img, *values)}

for option in options:

    function = partial(combine, values=values, option=option)
    functions[option] = function

    scores = [ssim(function(a), b) for a, b in pairs]
    rows.append([option, np.mean(scores)])
    print(rows[-1], flush=True)

table = pd.DataFrame(rows, columns=['Method', 'SSIM'])
table.to_csv(root / 'results/Combined_validation.csv', index=False)

print(recognize('validation', functions))
