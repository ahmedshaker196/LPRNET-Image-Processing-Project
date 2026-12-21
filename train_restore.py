import random
import numpy as np
import torch
from torch import nn
from data import root, dataset, read_pair, get_names
from plate_restore import make_network, normalize
import pandas as pd
import time


def training_files():

    blur = {p.name for p in (dataset / 'blur').glob('*.jpg')}
    sharp = {p.name for p in (dataset / 'sharp').glob('*.jpg')}

    excluded = set(get_names('test') + get_names('validation'))
    files = sorted((blur & sharp) - excluded)

    random.Random(10).shuffle(files)

    return files[:8000]


def load(files):

    pairs = []

    for file in files:

        blur, sharp = read_pair(file)
        pairs.append([normalize(blur), normalize(sharp)])

    return torch.from_numpy(np.array(pairs))


if __name__ == '__main__':

    torch.manual_seed(10)
    torch.set_num_threads(4)
    start = time.time()

    files = training_files()
    pd.DataFrame({'Image': files}).to_csv(root / 'train_images.csv', index=False)

    valid = load(get_names('validation')[:128])
    train = load(files)

    print(len(files), time.time() - start, flush=True)

    net = make_network().to(memory_format=torch.channels_last)
    optimizer = torch.optim.AdamW(net.parameters(), lr=0.002)
    loss_function = nn.L1Loss()
    best = float('inf')
    history = []

    for epoch in range(1):

        net.train()
        total = 0

        for indices in torch.randperm(len(train)).split(64):

            batch = train[indices]
            output = net(batch[:, :1].contiguous())
            loss = loss_function(output, batch[:, 1:])

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total += loss.item() * len(indices)

        net.eval()

        with torch.inference_mode():
            predicted = net(valid[:, :1].contiguous())
            score = loss_function(predicted, valid[:, 1:]).item()

        if score < best:

            best = score
            torch.save(net.state_dict(), root / 'model/restore.pt')

        history.append([epoch + 1, total / len(train), score])
        print(history[-1], time.time() - start, flush=True)

        table = pd.DataFrame(history, columns=['Epoch', 'Train MAE', 'Validation MAE'])
        table.to_csv(root / 'results/training.csv', index=False)
