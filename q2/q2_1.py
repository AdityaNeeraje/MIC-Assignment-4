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

all_selected_indices = np.load('selected_indices.npy', allow_pickle=True).astype('float64').transpose(0, 2, 1)

def solve_for_rotation(image1, image2):
    combined_image = image1 @ image2.T
    U, S, Vt = np.linalg.svd(combined_image)
    det = np.linalg.det(U @ Vt)
    # Vt[-1] *= det[:, None]
    R = U @ Vt
    return R

def compute_cost(image, image_set, R):
    cost = np.sum((image[None,:,:] - (R @ image_set[:, :, :]))**2)
    return cost

def solve_for_rotation_vectorized(image, image_set):
    combined_image = image[None, :, :] @ image_set.transpose(0, 2, 1)
    # print(combined_image.shape)
    U, S, Vt = np.linalg.svd(combined_image, full_matrices=False)
    # matches image_set to V
    det = np.linalg.det(U @ Vt)
    Vt[:, -1] *= det[:, None]
    R = U @ Vt
    return R

def find_optimal_transformations(z, image_set):
    R = solve_for_rotation_vectorized(z, image_set)
    return R

def compute_new_z(image, R):
    return np.mean(R @ image[:, :, :], axis=0)

# z = image1[0]
# R = find_optimal_transformations(z, image1)
# print(compute_cost(z, image1, R))
# z_new = compute_new_z(image1, R)
# R_new = find_optimal_transformations(z_new, image1)
# print(compute_cost(z_new, image1, R_new))
# plt.scatter(z[0,:], z[1,:], color='blue', alpha=0.5, label='Initial Shape')
# plt.scatter(z_new[0,:], z_new[1,:], color='red', alpha=0.5, label='New Shape')
# plt.legend()
# plt.show()

# theta = np.random.uniform(0, 2*np.pi)
# rotation_matrix = np.array([[np.cos(theta), -np.sin(theta)], [np.sin(theta), np.cos(theta)]])
# print(rotation_matrix.shape, image1[1].shape)
# special_image = rotation_matrix@(image1[1])
# R = solve_for_rotation(image1[0], special_image)
# # print(image1[1].shape)
# plt.scatter(image1[0,0,:], image1[0,1,:], color='blue', alpha=0.5, label='img1')
# plt.scatter(special_image[0,:], special_image[1,:], color='purple', alpha=0.5, label='img2_orig')
# plt.scatter((R@special_image)[0,:], (R@special_image)[1,:], color='red', alpha=0.5, label='img2')
# plt.legend()
# plt.show()

# z = np.random.uniform(np.min(image1[0,:,:]), np.max(image1[0,:,:]), size=(image1.shape[1], image1.shape[2]))
all_selected_indices-=np.mean(all_selected_indices, axis=(2), keepdims=True)
# all_selected_indices/=np.linalg.norm(all_selected_indices, axis=(1,2), keepdims=True)
z = np.mean(all_selected_indices, axis=0)
orig_z = z.copy()
for _ in range(10):
    R = find_optimal_transformations(z, all_selected_indices)
    print(compute_cost(z, all_selected_indices, R))
    z = compute_new_z(all_selected_indices, R)

plt.scatter(z[0], z[1], color='red', alpha=0.5, label='Final Shape')
for i in range(all_selected_indices.shape[0]):
    plt.scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
plt.legend()
plt.savefig('aligned_images_code11.png')
plt.close()

plt.scatter(z[0], z[1], color='red', alpha=0.5, label='Final Shape')
plt.savefig('mean_image_code11.png')
plt.close()

aligned_points = R[:, :, :]@all_selected_indices[:,:,:]
aligned_points-=z[None, :, :]
aligned_points = np.hstack((aligned_points[:, 0, :], aligned_points[:, 1, :]))

covariance_matrix = np.cov(aligned_points, rowvar=False)
eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)
eigenvalues=eigenvalues.real
eigenvectors=eigenvectors.real
sorted_indices = np.argsort(eigenvalues)[::-1]
sorted_eigenvalues = eigenvalues[sorted_indices]
sorted_eigenvectors = eigenvectors[:, sorted_indices]
plt.plot(sorted_eigenvalues, marker='o')
plt.savefig('eigenvalues_code11.png')
plt.close()
plt.plot(sorted_eigenvalues[:3], marker='o')
plt.savefig('top_3_eigenvalues_code11.png')
plt.close()
print("Top 3 Eigenvalues:", sorted_eigenvalues[:3])
# print("Eigenvectors:\n", sorted_eigenvectors[:3, :])

variation_1_max = np.argmax(aligned_points[:, :] @ sorted_eigenvectors[:, 0])
variation_2_max = np.argmax(aligned_points[:, :] @ sorted_eigenvectors[:, 1])
variation_3_max = np.argmax(aligned_points[:, :] @ sorted_eigenvectors[:, 2])
variation_1_min = np.argmin(aligned_points[:, :] @ sorted_eigenvectors[:, 0])
variation_2_min = np.argmin(aligned_points[:, :] @ sorted_eigenvectors[:, 1])
variation_3_min = np.argmin(aligned_points[:, :] @ sorted_eigenvectors[:, 2])

num_points = all_selected_indices.shape[2]
num_points = all_selected_indices.shape[2]
fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0]+aligned_points[variation_1_max, :num_points], z[1]+aligned_points[variation_1_max, num_points:], color='blue', alpha=0.5, label='Max Variation 1')
axes[3].scatter(z[0]+aligned_points[variation_1_min, :num_points], z[1]+aligned_points[variation_1_min, num_points:], color='cyan', alpha=0.5, label='Min Variation 1')
plt.legend()
plt.savefig('variation_1_code11.png')
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
axes[2].scatter(z[0]+2*np.sqrt(eigenvalues[0])*eigenvectors[:num_points, 0], z[1]+2*np.sqrt(eigenvalues[0])*eigenvectors[num_points:, 0], color='blue', alpha=0.5, label='Max Variation 1')
axes[3].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
axes[3].scatter(z[0]-2*np.sqrt(eigenvalues[0])*eigenvectors[:num_points, 0], z[1]-2*np.sqrt(eigenvalues[0])*eigenvectors[num_points:, 0], color='cyan', alpha=0.5, label='Min Variation 1')
plt.legend()
plt.savefig('Mean+-2std_Eigenvector_1_code11.png')
plt.close()


fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0]+aligned_points[variation_2_max, :num_points], z[1]+aligned_points[variation_2_max, num_points:], color='blue', alpha=0.5, label='Max Variation 2')
axes[3].scatter(z[0]+aligned_points[variation_2_min, :num_points], z[1]+aligned_points[variation_2_min, num_points:], color='cyan', alpha=0.5, label='Min Variation 2')
plt.legend()
plt.savefig('variation_2_code11.png')
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
axes[2].scatter(z[0]+2*np.sqrt(eigenvalues[1])*eigenvectors[:num_points, 1], z[1]+2*np.sqrt(eigenvalues[1])*eigenvectors[num_points:, 1], color='blue', alpha=0.5, label='Max Variation 2')
axes[3].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
axes[3].scatter(z[0]-2*np.sqrt(eigenvalues[1])*eigenvectors[:num_points, 1], z[1]-2*np.sqrt(eigenvalues[1])*eigenvectors[num_points:, 1], color='cyan', alpha=0.5, label='Min Variation 2')
plt.legend()
plt.savefig('Mean+-2std_Eigenvector_2_code11.png')
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0]+aligned_points[variation_3_max, :num_points], z[1]+aligned_points[variation_3_max, num_points:], color='blue', alpha=0.5, label='Max Variation 3')
axes[3].scatter(z[0]+aligned_points[variation_3_min, :num_points], z[1]+aligned_points[variation_3_min, num_points:], color='cyan', alpha=0.5, label='Min Variation 3')
plt.legend()
plt.savefig('variation_3_code11.png')
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
axes[2].scatter(z[0]+2*np.sqrt(eigenvalues[2])*eigenvectors[:num_points, 2], z[1]+2*np.sqrt(eigenvalues[2])*eigenvectors[num_points:, 2], color='blue', alpha=0.5, label='Max Variation 3')
axes[3].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
axes[3].scatter(z[0]-2*np.sqrt(eigenvalues[2])*eigenvectors[:num_points, 2], z[1]-2*np.sqrt(eigenvalues[2])*eigenvectors[num_points:, 2], color='cyan', alpha=0.5, label='Min Variation 3')
plt.legend()
plt.savefig('Mean+-2std_Eigenvector_3_code11.png')
plt.close()