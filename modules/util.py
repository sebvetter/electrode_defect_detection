import cv2

def load(f):
    '''
    Load an image and if it is not yet oriented horizontally, turn it horizontally.
    '''
    img = cv2.imread(f, cv2.IMREAD_COLOR)
    if img.shape[0] > img.shape[1]:
        img = img.swapaxes(0, 1)[::-1,:,:]
    return img