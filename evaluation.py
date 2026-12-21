import cv2
import numpy as np
import pandas as pd
from skimage.metrics import structural_similarity, peak_signal_noise_ratio

from data import get_names, read_pair, root
from filters import methods


def measure(sharp, out):

    error = sharp.astype(float) - out

    mse = np.mean(error ** 2)
    mae = np.mean(np.abs(error))

    psnr = peak_signal_noise_ratio(sharp, out, data_range=255)
    ssim = structural_similarity(sharp, out, data_range=255)

    return psnr, ssim, mse, mae


def evaluate():
    cv2.setNumThreads(1)

    rows = []
    names = get_names('test')

    for i, name in enumerate(names):

        blur, sharp = read_pair(name)
        images = {'Original': blur}

        for method in methods:

            function = methods[method]
            images[method] = function(blur)

        for method, img in images.items():

            scores = measure(sharp, img)
            rows.append([name, method, blur.mean(), *scores])

        if i < 10:

            folder = root / 'results' / name[:-4]
            folder.mkdir(exist_ok=True)
            images['Sharp'] = sharp

            for method, img in images.items():
                cv2.imencode('.png', img)[1].tofile(folder / (method + '.png'))

    metrics = ['PSNR', 'SSIM', 'MSE', 'MAE']
    table = pd.DataFrame(rows, columns=['Image', 'Method', 'Brightness'] + metrics)

    summary = table.groupby('Method', sort=False)[metrics].mean()
    table['Group'] = np.where(table.Brightness < 85, 'Darker', 'Other')

    grouped = table.groupby(['Group', 'Method'])[metrics].mean()
    table.to_csv(root / 'results/details.csv', index=False)
    summary.to_csv(root / 'results/performance.csv')
    grouped.to_csv(root / 'results/brightness.csv')

    return summary


if __name__ == '__main__':

    print(evaluate().round(4))
