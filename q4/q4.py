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
from skimage.transform import downscale_local_mean

data_path = '../data/anatomicalSegmentations/'

# combined_images = [None]*(len(os.listdir(data_path))-1)
# for filename in os.listdir(data_path):
#     if filename.endswith('.png'):
#         data = plt.imread(os.path.join(data_path, filename))
#         combined_images[int(filename[:-4]) - 1] = downscale_local_mean(data, (4, 4)).flatten()
# combined_images = np.array(combined_images)
# np.save('combined_images.npy', combined_images)

combined_images = np.load('combined_images.npy')

def pca(images_flattened):
    covariances = np.cov(images_flattened, rowvar=False)
    eigenvalues, eigenvectors = np.linalg.eig(covariances)
    eigenvalues = eigenvalues.real
    eigenvectors = eigenvectors.real
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    return eigenvalues, eigenvectors

eigenvalues, eigenvectors = pca(combined_images)
plt.plot(eigenvalues, marker='o')
plt.savefig('eigenvalues.png')
plt.close()
plt.plot(eigenvalues[:3], marker='o')
plt.savefig('Top 3 Eigenvalues.png')
plt.close()

mean_image = np.mean(combined_images, axis=0)
plt.imshow(mean_image.reshape(64, 64), cmap='gray')
plt.axis('off')
plt.savefig('mean_image.png')
plt.close()

mean_image=mean_image.flatten()
for i in range(2):
    max_image_eig = np.argmax((combined_images - mean_image[None, :])@eigenvectors[:, i])
    min_image_eig = np.argmin((combined_images - mean_image[None, :])@eigenvectors[:, i])
    fig, ax = plt.subplots(1, 3, figsize=(15, 5))
    ax[0].imshow(mean_image.reshape(64, 64), cmap='gray')
    ax[0].set_title('Mean Image')
    ax[1].imshow(combined_images[max_image_eig].reshape(64, 64), cmap='gray')
    ax[1].set_title(f'Max along PC {i+1}')
    ax[2].imshow(combined_images[min_image_eig].reshape(64, 64), cmap='gray')
    ax[2].set_title(f'Min along PC {i+1}')
    # plt.savefig(f'variation_along_PC_{i+1}.png')
    # plt.close()
    # plt.imshow(mean_image.reshape(64, 64), cmap='gray')
    ax[0].contour(eigenvectors[:, i].reshape(64, 64), levels=10, colors='red')
    plt.axis('off')
    plt.savefig(f'variation_along_PC_{i+1}.png')
    plt.close()

distored_data_path = '../data/anatomicalSegmentationsDistorted/'
distorted_images = [None]*(len(os.listdir(distored_data_path)))
for filename in os.listdir(distored_data_path):
    if filename.endswith('.png'):
        data = plt.imread(os.path.join(distored_data_path, filename))
        # print(int(filename[:-4][-3:]))
        distorted_images[int(filename[:-4][-3:])] = data.flatten()
distorted_images = np.array(distorted_images)

reconstructed_images = mean_image[None, :] + (distorted_images - mean_image[None, :])@eigenvectors[:, :3]@eigenvectors[:, :3].T
for i in range(distorted_images.shape[0]):
    plt.imshow(reconstructed_images[i].reshape(64, 64), cmap='gray')
    plt.axis('off')
    plt.savefig(f'./reconstructed_images/{(i):03d}.png')
    plt.close()