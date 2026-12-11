import numpy as np

def _next_pow_2(x):
    return 1<<(x-1).bit_length()

def ncc(x,y):
    if len(x.shape) == 2:
        x = np.squeeze(x,0)
        y = np.squeeze(y,0)
    
    l = _next_pow_2(2*len(x)-1)
    cc = np.fft.ifft(np.fft.fft(x,n=l) * np.conjugate(np.fft.ifft(y,n=l)))
    return np.max(cc)
def ncc_b(x,y):
    l = _next_pow_2(2*len(x)-1)
    cc = np.fft.ifft(np.fft.fft(x,n=l) * np.conjugate(np.fft.ifft(y,n=l)))
    return np.max(cc / len(x))
def ncc_u(x,y):
    l = _next_pow_2(2*len(x)-1)
    cc = np.fft.ifft(np.fft.fft(x,n=l) * np.conjugate(np.fft.ifft(y,n=l)))
    return np.max(cc / (len(x) - np.abs(l - len(x))))
def ncc_c(x,y):
    l = _next_pow_2(2*len(x)-1)
    cc = np.fft.ifft(np.fft.fft(x,n=l) * np.conjugate(np.fft.ifft(y,n=l)))
    return np.max(cc / (np.linalg.norm(x) * np.linalg.norm(y)))