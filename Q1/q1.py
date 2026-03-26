import scipy.io
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm, trange
from scipy.special import i0, i1
from enum import Enum
import h5py
from numpy.lib.stride_tricks import sliding_window_view
import numpy as np
import matplotlib.pyplot as plt
from skimage.data import shepp_logan_phantom
from skimage.transform import resize,radon,iradon
from scipy.ndimage import map_coordinates
import os
from scipy.signal import convolve2d
from skimage.filters import gaussian

file1 = h5py.File('../data/hands2D.mat', 'r')
print(file1.keys())
image1 = np.array(file1['shapes'])


for i in range(2):
    plt.imshow(image1[:,:,i], cmap='gray')
    plt.savefig(f'orig_images/hand_{i}.png')
    plt.close()