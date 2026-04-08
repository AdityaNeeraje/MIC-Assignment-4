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

def kernel_pca(images_flattened, sigma=1):
    sq_dists = np.sum(images_flattened**2, axis=1, keepdims=True) + np.sum(images_flattened**2, axis=1) - 2 * images_flattened @ images_flattened.T
    K = np.exp(-sq_dists / (2*sigma**2))
    one_N = np.ones((K.shape[0], K.shape[0])) / K.shape[0]
    K_centered = K - one_N @ K - K @ one_N + one_N @ K @ one_N
    eigenvalues, eigenvectors = np.linalg.eigh(K_centered)
    idx = np.argsort(eigenvalues)[::-1]
    eigenvalues = eigenvalues[idx]
    eigenvectors = eigenvectors[:, idx]
    return eigenvalues, eigenvectors, K, K_centered

def projection(images_flattened, target_image, eigenvectors, eigenvalues, K, sigma=1, n_eigs=3):
    Kx = np.exp(-np.sum((images_flattened - target_image)**2, axis=1)/(2*sigma**2))
    Kx_centered = Kx - np.mean(K, axis=0) - np.mean(Kx) + np.mean(K)

    projections = eigenvectors[:, :n_eigs].T @ Kx_centered / np.sqrt(eigenvalues[:n_eigs])
    alphas = eigenvectors[:, :n_eigs] @ projections
    # alphas /= (np.linalg.norm(alphas) + 1e-8)
    return alphas

def compute_beta(images_flattened, target_image, eigenvectors, eigenvalues, K, sigma=1, n_eigs=3):
    Kx = np.exp(-np.sum((images_flattened - target_image)**2, axis=1)/(2*sigma**2))

    K_row_mean = np.mean(K, axis=0)
    K_all_mean = np.mean(K)
    Kx_mean = np.mean(Kx)

    Kx_centered = Kx - K_row_mean - Kx_mean + K_all_mean

    c = (eigenvectors[:, :n_eigs].T @ Kx_centered) / np.sqrt(eigenvalues[:n_eigs])

    beta = np.sum(
        (c / np.sqrt(eigenvalues[:n_eigs]))[:, None] * eigenvectors[:, :n_eigs].T,
        axis=0
    )

    return beta

def rbf_preimage(images_flattened, x_new, eigenvectors, eigenvalues, K, sigma, n_eigs=3, iters=100):
    alphas = projection(images_flattened, x_new, eigenvectors, eigenvalues, K, sigma, n_eigs)
    x = alphas @ images_flattened

    for _ in range(iters):
        Ky = np.exp(-np.sum((images_flattened - x)**2, axis=1)/(2*sigma**2))
        # print(alphas.shape, K.shape, images_flattened.shape)
        numerator = np.sum((alphas * Ky)[:,None] * images_flattened, axis=0)
        denominator = np.sum((alphas * Ky))
        x = numerator / (denominator + 1e-8)

    return x

def preimage_mean(images_flattened, sigma=1, iters=100):
    x = np.mean(images_flattened, axis=0)
    for _ in range(iters):
        weights = np.exp(-np.sum((images_flattened - x)**2, axis=1)/(2*sigma**2))
        x = np.sum(weights[:, None] * images_flattened, axis=0)/(1e-8 + np.sum(weights))
    return x

# Note that np.sqrt(np.median(pdist(combined_images, 'sqeuclidean')) / 2) was 8.9, motivating using 10 as sigma.
sigma=10
eigenvalues, eigenvectors, K, K_centered = kernel_pca(combined_images, sigma=sigma)
plt.plot(eigenvalues, marker='o')
plt.savefig('eigenvalues_kpca.png')
plt.close()
plt.plot(eigenvalues[:3], marker='o')
plt.savefig('Top 3 Eigenvalues_kpca.png')
plt.close()

mean_preimage = preimage_mean(combined_images, sigma=sigma, iters=100)
plt.imshow(mean_preimage.reshape(64, 64), cmap='gray')
plt.axis('off')
plt.savefig('mean_image_kpca.png')
plt.close()

distored_data_path = '../data/anatomicalSegmentationsDistorted/'
distorted_images = [None]*(len(os.listdir(distored_data_path)))
for filename in os.listdir(distored_data_path):
    if filename.endswith('.png'):
        data = plt.imread(os.path.join(distored_data_path, filename))
        # print(int(filename[:-4][-3:]))
        # distorted_images[int(filename[:-4][-3:])] = data.flatten()
        n_eigs = 5
        reconstructed_image = rbf_preimage(combined_images, data.flatten(), eigenvectors, eigenvalues, K, sigma=sigma, n_eigs=n_eigs, iters=100)
        plt.imshow(reconstructed_image.reshape(64, 64), cmap='gray')
        plt.axis('off')
        plt.savefig(f'reconstructed_images_kpca/{filename[:-4][-3:]}_neigs={n_eigs}.png')
        plt.close()
# distorted_images = np.array(distorted_images)

