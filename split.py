from data import dataset, root
import random
import pandas as pd


blur = {p.name for p in (dataset / 'blur').glob('*.jpg')}
sharp = {p.name for p in (dataset / 'sharp').glob('*.jpg')}

names = sorted(blur & sharp)
print('Matching pairs', len(names))

previous = random.Random(42).sample(names, 600)

names = sorted(set(names) - set(previous))

for seed in [17, 27, 81, 246]:

    previous = random.Random(seed).sample(names, 500)
    names = sorted(set(names) - set(previous))


old_calibration = random.Random(91).sample(names, 2000)
remaining = sorted(set(names) - set(old_calibration))

old_test = random.Random(2026).sample(remaining, 500)
remaining = sorted(set(remaining) - set(old_test))

sample = random.Random(712).sample(remaining, 1000)
validation = sample[:500]
test = sample[500:]

table = pd.DataFrame({'Image': validation + test,
                      'Group': ['validation'] * 500 + ['test'] * 500})

table.to_csv(root / 'split.csv', index=False)
