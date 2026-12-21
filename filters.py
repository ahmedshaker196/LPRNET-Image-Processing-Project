from enhancement import histogram_equalization, clahe, gamma_correction
from enhancement import unsharp, gaussian, median
from restoration import wiener
from combinations import mix


def clahe_filter(img):

    return clahe(img, 0.5)


def gamma_filter(img):

    return gamma_correction(img, 0.97)


def unsharp_filter(img):

    return unsharp(img, 0.15)


def wiener_filter(img):

    return wiener(img, 29, 10, 0.3)


def combined_filter(img):

    contrast = clahe_filter(img)
    first = mix(img, contrast, 0.15)

    return wiener_filter(first)


methods = {
    'CLAHE': clahe_filter,
    'Gamma': gamma_filter,
    'Unsharp': unsharp_filter,
    'Wiener': wiener_filter,
    'Combined': combined_filter,
    'Histogram': histogram_equalization,
    'Median': median,
    'Gaussian': gaussian,
}
