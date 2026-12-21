from search import compare
from data import get_names, read_pair
from restoration import wiener


pairs = [read_pair(name) for name in get_names('validation')]

settings = [[length, angle, k] for length in [25, 29, 33]
            for angle in [5, 10] for k in [0.3, 0.6, 0.9]]

compare('Refined', wiener, settings, pairs)

