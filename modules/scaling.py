import numpy as np
from scipy.optimize import curve_fit

def standard_scale(img):
    '''
    Scale an image in a way that its mean equals zero and its standard deviation equals 1.
    '''
    return (img - np.mean(img)) / np.std(img)


def one_zero_scaling(img):
    '''
    Scale an image in a way that its minimum equals zero and its maximum equals 1.
    '''
    return (img - np.min(img)) / (np.max(img) - np.min(img))


def brightness_function(x, amplitude, shift, distance):
    '''
    A physics motivated function to model the brightness of a light sorce with the inverse square law.
    '''
    return amplitude / ((x - shift)**2 + distance**2)


def scale_brightness(img):
    '''
    Scale the brightness of an image by fitting the row and column wise brightness and dividing the original by those.
    '''
    row_wise_mean = np.mean(img, axis=1)
    col_wise_mean = np.mean(img, axis=0)

    row_pars, _ = curve_fit(brightness_function, xdata=np.linspace(0, len(row_wise_mean), len(row_wise_mean), endpoint=True),
                        ydata=row_wise_mean, p0=[100, -len(row_wise_mean)/2, 100])
    col_pars, _ = curve_fit(brightness_function, xdata=np.linspace(0, len(col_wise_mean), len(col_wise_mean), endpoint=True),
                            ydata=col_wise_mean, p0=[100, -len(col_wise_mean)/2, 100])
    x = np.linspace(0, len(col_wise_mean), len(col_wise_mean), endpoint=True)
    col_wise_fit = brightness_function(x, *col_pars)
    x = np.linspace(0, len(row_wise_mean), len(row_wise_mean), endpoint=True)
    row_wise_fit = brightness_function(x, *row_pars)
    scaled_image = img / row_wise_fit[:, np.newaxis]
    scaled_image = scaled_image / col_wise_fit[np.newaxis, :]
    return scaled_image