import numpy as np
import cv2
import skimage
import scipy.signal

def smooth(img, sigma):
    return skimage.filters.gaussian(img, sigma=sigma, channel_axis=-1)

def sharpen_gray(img, kernel):
    return scipy.signal.convolve2d(img, kernel, 'same')

def sharpen_rgb(img, kernel):
    sharpened = np.zeros_like(img, dtype=float)
    for i in range(3):
        sharpened[:,:,i] = scipy.signal.convolve2d(img[:,:,i], kernel, 'same')
    return sharpened

def unsharpen(img, radius, amount):
    return skimage.filters.unsharp_mask(img, radius=radius, amount=amount, channel_axis=0)

def increase_contrast(img, clip_limit=2., tile_grid_size=(5, 5)):
    '''
    From https://stackoverflow.com/questions/39308030/how-do-i-increase-the-contrast-of-an-image-in-python-opencv
    '''
    # converting to LAB color space
    lab = cv2.cvtColor(img, cv2.COLOR_RGB2LAB)
    l_channel, a, b = cv2.split(lab)

    # Applying CLAHE to L-channel
    # feel free to try different values for the limit and grid size:
    clahe = cv2.createCLAHE(clipLimit=clip_limit, tileGridSize=tile_grid_size)
    cl = clahe.apply(l_channel)

    # merge the CLAHE enhanced L-channel with the a and b channel
    limg = cv2.merge((cl, a, b))

    # Converting image from LAB Color model to RGB color space
    return cv2.cvtColor(limg, cv2.COLOR_LAB2RGB)

def adjust_gamma(img, gamma=1.0):
    ''' 
    From: https://stackoverflow.com/questions/67672448/gamma-correction-in-python
    '''
    # build a lookup table mapping the pixel values [0, 255] to
    # their adjusted gamma values
    invGamma = 1.0 / gamma
    table = np.array([((i / 255.0) ** invGamma) * 255
        for i in np.arange(0, 256)]).astype("uint8")
    # apply gamma correction using the lookup table
    return cv2.LUT(img, table)

def dilate(img, kernel_size):
    return cv2.dilate(img, cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size), iterations=1)

def erode(img, kernel_size):
    return cv2.erode(img, cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size), iterations=1)

def opening(img, kernel_size):
    return cv2.morphologyEx(img, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_RECT, kernel_size))

