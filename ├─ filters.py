import numpy as np

def fft2c(x):
    return np.fft.fftshift(np.fft.fft2(x))

def ifft2c(X):
    return np.real(np.fft.ifft2(np.fft.ifftshift(X)))

def circular_mask(h, w, radius, highpass=False):
    cy, cx = h // 2, w // 2
    y, x = np.ogrid[:h, :w]
    dist = np.sqrt((y - cy)**2 + (x - cx)**2)
    mask = dist <= radius
    if highpass:
        mask = ~mask
    return mask.astype(np.float32)

def lowpass(img, radius):
    X = fft2c(img)
    m = circular_mask(img.shape[0], img.shape[1], radius, False)
    return np.clip(ifft2c(X * m), 0, 1)

def highpass(img, radius):
    X = fft2c(img)
    m = circular_mask(img.shape[0], img.shape[1], radius, True)
    return np.clip(ifft2c(X * m), 0, 1)
