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


def otsu_threshold(arr, bins=20):
    hist, bin_edges = np.histogram(arr, bins=bins)
    hist = hist.astype(float)

    prob = hist / hist.sum()
    cum_prob = np.cumsum(prob)
    cum_mean = np.cumsum(prob * bin_edges[:-1])

    global_mean = cum_mean[-1]

    between_var = (global_mean * cum_prob - cum_mean)**2 / (cum_prob * (1 - cum_prob) + 1e-10)

    idx = np.argmax(between_var)
    return bin_edges[idx]

def flood_fill(boundary_points, start_point):
    mask = np.zeros(boundary_points.shape[0], dtype=bool)
    to_visit = [start_point]
    while to_visit:
        current = to_visit.pop()
        if mask[current]:
            continue
        mask[current] = True
        neighbors = np.where(np.sum(np.abs(boundary_points[current][None, :] - boundary_points), axis=1) <= 2)[0]
        to_visit.extend(neighbors)
        to_visit.remove(current)
    return mask

data_path = '../data/anatomicalSegmentations/'

n = 29
theta = np.linspace(90/(n+1), 180-90/(n+1), n+1)
tan_theta = np.tan(np.radians(theta))
all_selected_indices = [None]*(len(os.listdir(data_path))-1)
for filename in os.listdir(data_path):
    if filename.endswith('.png'):
        data = plt.imread(os.path.join(data_path, filename))
        data_binary = (data > 0.5).astype(int)
        boundary_points = np.roll(data_binary, 1, axis=0)+np.roll(data_binary, -1, axis=0)+np.roll(data_binary, 1, axis=1)+np.roll(data_binary, -1, axis=1)
        # print(np.unique(boundary_points))
        boundary_points = np.argwhere((0 < boundary_points) & (boundary_points < 4) & (data_binary==1))
        boundary_points = np.stack((boundary_points[:, 1:2], boundary_points[:, 0:1]), axis=1).squeeze(2)
        boundary_points -= np.array([data.shape[0]//2, data.shape[1]//2])[None, :]
        norms = np.linalg.norm(boundary_points, axis=1)
        closest_to_origin = np.argmin(norms)
        inner_mask = flood_fill(boundary_points, closest_to_origin)
        distances = np.abs(boundary_points[:, 1][:, None] - tan_theta * boundary_points[:, 0][:, None]) / np.sqrt(1 + tan_theta**2)
        min_distances_inner = np.argmin(np.where(((boundary_points[:,1] >= 0) & (inner_mask))[:,None], distances, np.inf), axis=0)
        min_distances_neg_inner = np.argmin(np.where(((boundary_points[:,1] <= 0) & (inner_mask))[:,None], distances, np.inf), axis=0)
        min_distances_outer = np.argmin(np.where(((boundary_points[:,1] >= 0) & (~inner_mask))[:,None], distances, np.inf), axis=0)
        min_distances_neg_outer = np.argmin(np.where(((boundary_points[:,1] <= 0) & (~inner_mask))[:,None], distances, np.inf), axis=0)
        selected_indices = np.concatenate((min_distances_inner, min_distances_neg_inner, min_distances_outer, min_distances_neg_outer), axis=0)
        plt.imshow(data_binary, cmap='gray')
        plt.scatter(data.shape[0]//2+boundary_points[selected_indices,0], data.shape[1]//2+boundary_points[selected_indices, 1], color='red', alpha=0.5)
        plt.savefig(f'./selected_points/{filename[:-4]}_selected_points.png')
        # plt.show()
        plt.close()
        print(boundary_points[selected_indices].shape)
        all_selected_indices[int(filename[:-4]) - 1] = boundary_points[selected_indices]
np.save('selected_indices.npy', np.array(all_selected_indices))