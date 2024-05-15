import numpy as np
import cv2
from scipy.signal import convolve2d

def horizontal_flipping(img):
    aug = img[::-1,:]
    return aug
    
def vertical_flipping(img):
    aug = img[:,::-1]
    return aug

def rotation(img, phi=None):
    '''
    Phi is in degree!
    '''
    if phi is None:
        phi = np.random.rand() * 360
    img_shape = np.array([img.shape[1], img.shape[0]])
    image_center = tuple(img_shape / 2)
    rot_mat = cv2.getRotationMatrix2D(image_center, phi, 1.0)
    result = cv2.warpAffine(img, rot_mat, img_shape, flags=cv2.INTER_LINEAR)
    return result

def translation(img, drow=None, dcol=None, padding=0):
    '''
    If we translate (shift in x and y) an image we need to decide what happens to the newly empty space at the edge of the image.
    That is the padding. Valid parameters are numbers, then the padding will be a constant value, or "noise" or "cycle".
    Noise padding will be random uniform noise in the same intensity as the image.
    Cyclic padding will cycle the images edges.
    '''
    nrows, ncols= img.shape[:2]
    # Random row translation from (-1/4, 1/4) of max
    if drow is None:
        drow = int(np.random.rand() * nrows/2. - nrows/4.)
    # Random row translation from (-1/4, 1/4) of max
    if dcol is None:
        dcol = int(np.random.rand() * ncols/2. - ncols/4.)
    # Check for valid translation values
    if not(-nrows < drow < nrows):
        raise ValueError(f'Row translation must be witihn image dimensions. Got drow={drow} for image with shape {(nrows, ncols)}.')
    if not(-ncols < dcol < ncols):
        raise ValueError(f'Col translation must be witihn image dimensions. Got dcol={dcol} for image with shape {(nrows, ncols)}.')
    
    # Constant padding
    if isinstance(padding, float) or isinstance(padding, int):
        aug = np.roll(img, shift=[drow, dcol], axis=[0, 1])
        if drow >= 0:
            aug[:drow,:,:] = padding
        else:
            aug[nrows+drow:,:,:] = padding
        if dcol >= 0:
            aug[:,:dcol,:] = padding
        else:
            aug[:,ncols+dcol:,:] = padding
        return aug
    
    # Other paddings
    valid_paddings = ['noise', 'cycle']
    if padding not in valid_paddings:
        raise ValueError(f'padding has to either be a number or be in {valid_paddings}. Got {padding} instead.')
    if padding == 'cycle':
        return np.roll(img, shift=[drow, dcol], axis=[0, 1])
    if padding == 'noise':
        maxv = np.max(img)
        minv = np.min(img)
        aug = np.roll(img, shift=[drow, dcol], axis=[0, 1])
        if drow >= 0:
            aug[:drow,:,:] = np.random.uniform(low=minv, high=maxv, size=[drow, ncols, img.shape[2]])
        else:
            aug[nrows+drow:,:,:] = np.random.uniform(low=minv, high=maxv, size=[-drow, ncols, img.shape[2]])
        if dcol >= 0:
            aug[:,:dcol,:] = np.random.uniform(low=minv, high=maxv, size=[nrows, dcol, img.shape[2]])
        else:
            aug[:,ncols+dcol:,:] = np.random.uniform(low=minv, high=maxv, size=[nrows, -dcol, img.shape[2]])
        return aug
    raise NotImplementedError('Didnt parse padding. This should not happen...')

def noise_injection(img, alpha=0.1):
    minv, maxv = alpha*np.min(img), alpha*np.max(img)
    if np.issubdtype(img.dtype, np.integer):
        return img + np.random.randint(low=minv, high=maxv, size=img.shape)
    else:
        return img + np.random.uniform(low=minv, high=maxv, size=img.shape)
    

def random_erasing(img, method='random'):
    patch_height = np.random.randint(low=1, high=int(0.3*img.shape[0]))
    patch_width = np.random.randint(low=1, high=int(0.3*img.shape[1]))
    r0 = np.random.randint(low=0, high=img.shape[0]-patch_height)
    c0 = np.random.randint(low=0, high=img.shape[1]-patch_width)
    if isinstance(method, float) or isinstance(method, int):
        aug = np.copy(img)
        aug[r0:r0+patch_height,c0:c0+patch_width] = method
        return aug

    valid_methods = ['random', 'mean']
    if method not in valid_methods:
        raise ValueError(f'Method has to either be a number or be in {valid_methods}. Got {method} instead.')
    if method == 'random':
        minv, maxv = np.min(img), np.max(img)
        aug = np.copy(img)
        aug[r0:r0+patch_height,c0:c0+patch_width] = np.random.uniform(low=minv, high=maxv, 
                                                                      size=(patch_height, patch_width, img.shape[-1]))
        return aug
    if method == 'mean':
        aug = np.copy(img)
        aug[r0:r0+patch_height,c0:c0+patch_width] = np.mean(img)
        return aug
    raise NotImplementedError('Didnt parse method. This should not happen...')