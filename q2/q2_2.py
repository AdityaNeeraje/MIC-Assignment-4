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

print(all_selected_indices.shape)

for i in range(all_selected_indices.shape[0]):
    plt.scatter(all_selected_indices[i, 0, :], all_selected_indices[i, 1, :], color=np.random.rand(3), alpha=0.5)
plt.savefig('boundary_points.png')
plt.close()

def solve_for_rotation(image1, image2):
    y = np.hstack((image1[0,:], image1[1,:]))
    col1=np.hstack((image2[0,:], image2[1,:]))
    col2=np.hstack((-image2[1,:], image2[0,:]))

    ATA_00 = np.dot(col1, col1)
    ATA_01 = np.dot(col1, col2)
    ATA_11 = np.dot(col2, col2)

    ATy_0 = np.dot(col1, y)
    ATy_1 = np.dot(col2, y)

    det = ATA_00 * ATA_11 - ATA_01 * ATA_01

    theta0 = ( ATA_11 * ATy_0 - ATA_01 * ATy_1) / det
    theta1 = (-ATA_01 * ATy_0 + ATA_00 * ATy_1) / det

    R = np.array([[theta0, -theta1],
                [theta1,  theta0]])
    return R

def compute_cost(image, image_set, s, R, T):
    cost = np.sum((image[None,:,:] - s[:, None, None] * (R @ image_set[:, :, :]) - T[:, :, None])**2)
    return cost

def solve_for_rotation_vectorized(image, image_set):
    y = np.hstack((image[0,:], image[1,:]))
    col1 = np.hstack((image_set[:, 0, :], image_set[:, 1, :]))  
    col2 = np.hstack((-image_set[:, 1, :], image_set[:, 0, :]))
    ATA_00 = np.einsum('ij,ij->i', col1, col1)
    ATA_01 = np.einsum('ij,ij->i', col1, col2)
    ATA_11 = np.einsum('ij,ij->i', col2, col2)
    ATy_0 = np.einsum('ij,j->i', col1, y)
    ATy_1 = np.einsum('ij,j->i', col2, y)
    det = ATA_00 * ATA_11 - ATA_01 * ATA_01
    a = ( ATA_11 * ATy_0 - ATA_01 * ATy_1) / det
    b = (-ATA_01 * ATy_0 + ATA_00 * ATy_1) / det
    
    s = np.linalg.norm(np.stack((a, b), axis=1), axis=1)
    a/=s
    b/=s
    
    R = np.zeros((image_set.shape[0], 2, 2))
    R[:, 0, 0] = a
    R[:, 0, 1] = -b
    R[:, 1, 0] = b
    R[:, 1, 1] = a

    return s, R

def find_optimal_transformations(z, image_set):
    R = solve_for_rotation_vectorized(z, image_set)
    return R

def compute_new_z(image, s, R, T):
    mean_point = np.mean(s[:, None, None] * (R @ image[:, :, :]) - T[:, :, None], axis=0)
    return mean_point/np.linalg.norm(mean_point)

all_selected_indices-=np.mean(all_selected_indices, axis=(2), keepdims=True)
all_selected_indices/=np.linalg.norm(all_selected_indices, axis=(1,2), keepdims=True)
z = np.mean(all_selected_indices, axis=0) - np.mean(all_selected_indices, axis=(0,2))[:,None]
z/=np.linalg.norm(z)
orig_z = z.copy()
for _ in range(10):
    s, R = solve_for_rotation_vectorized(z, all_selected_indices)
    print(compute_cost(z, all_selected_indices, s, R, np.zeros((all_selected_indices.shape[0], 2))))
    z = compute_new_z(all_selected_indices, s, R, np.zeros((all_selected_indices.shape[0], 2)))

# plt.scatter(orig_z[0], orig_z[1], color='blue', alpha=0.5, label='Initial Shape')
# plt.scatter(z[0], z[1], color='red', alpha=0.5, label='Final Shape')
# plt.scatter(image1[0,0,:], image1[0,1,:], color='orange', alpha=0.5, label='First Shape')
# plt.scatter(((s[0]*R[0])@image1[0])[0,:], ((s[0]*R[0])@image1[0])[1,:], color='green', alpha=0.5, label='Rotated Shape')
# plt.legend()
# plt.show()

plt.scatter(z[0], z[1], color='red', alpha=0.5, label='Final Shape')
for i in range(all_selected_indices.shape[0]):
    plt.scatter(((s[i]*R[i])@all_selected_indices[i])[0,:], ((s[i]*R[i])@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
plt.legend()
plt.savefig('aligned_images_code22.png')
plt.close()

plt.scatter(z[0], z[1], color='red', alpha=0.5, label='Final Shape')
plt.savefig('mean_image_code22.png')
plt.close()

aligned_points = s[:, None, None]*(R[:, :, :]@all_selected_indices[:,:,:])
aligned_points-=z[None, :, :]
aligned_points = np.hstack((aligned_points[:, 0, :], aligned_points[:, 1, :]))

covariance_matrix = np.cov(aligned_points, rowvar=False)
eigenvalues, eigenvectors = np.linalg.eig(covariance_matrix)
eigenvalues=eigenvalues.real
eigenvectors=eigenvectors.real
sorted_indices = np.argsort(eigenvalues)[::-1]
sorted_eigenvalues = eigenvalues[sorted_indices]
plt.plot(sorted_eigenvalues, marker='o')
plt.savefig('eigenvalues_code22.png')
plt.close()
plt.plot(sorted_eigenvalues[:3], marker='o')
plt.savefig('top_3_eigenvalues_code22.png')
plt.close()
sorted_eigenvectors = eigenvectors[:, sorted_indices]
print("Top 3 Eigenvalues:", sorted_eigenvalues[:3])
# print("Eigenvectors:\n", sorted_eigenvectors[:3, :])

variation_1_max = np.argmax(aligned_points[:, :] @ sorted_eigenvectors[:, 0])
variation_2_max = np.argmax(aligned_points[:, :] @ sorted_eigenvectors[:, 1])
variation_3_max = np.argmax(aligned_points[:, :] @ sorted_eigenvectors[:, 2])
variation_1_min = np.argmin(aligned_points[:, :] @ sorted_eigenvectors[:, 0])
variation_2_min = np.argmin(aligned_points[:, :] @ sorted_eigenvectors[:, 1])
variation_3_min = np.argmin(aligned_points[:, :] @ sorted_eigenvectors[:, 2])

num_points = all_selected_indices.shape[2]
fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0]+aligned_points[variation_1_max, :num_points], z[1]+aligned_points[variation_1_max, num_points:], color='blue', alpha=0.5, label='Max Variation 1')
axes[3].scatter(z[0]+aligned_points[variation_1_min, :num_points], z[1]+aligned_points[variation_1_min, num_points:], color='cyan', alpha=0.5, label='Min Variation 1')
plt.legend()
plt.savefig('variation_1_code22.png')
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
plt.savefig('Mean+-2std_Eigenvector_1_code22.png')
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0]+aligned_points[variation_2_max, :num_points], z[1]+aligned_points[variation_2_max, num_points:], color='blue', alpha=0.5, label='Max Variation 2')
axes[3].scatter(z[0]+aligned_points[variation_2_min, :num_points], z[1]+aligned_points[variation_2_min, num_points:], color='cyan', alpha=0.5, label='Min Variation 2')
plt.legend()
plt.savefig('variation_2_code22.png')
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
plt.savefig('Mean+-2std_Eigenvector_2_code22.png')
plt.close()

fig, axes = plt.subplots(1, 4, figsize=(20, 4))
axes[0].scatter(z[0], z[1], color='red', alpha=0.5, label='Mean Shape')
for i in range(all_selected_indices.shape[0]):
    axes[1].scatter((R[i]@all_selected_indices[i])[0,:], (R[i]@all_selected_indices[i])[1,:], color=np.random.rand(3), alpha=0.5)
axes[2].scatter(z[0]+aligned_points[variation_3_max, :num_points], z[1]+aligned_points[variation_3_max, num_points:], color='blue', alpha=0.5, label='Max Variation 3')
axes[3].scatter(z[0]+aligned_points[variation_3_min, :num_points], z[1]+aligned_points[variation_3_min, num_points:], color='cyan', alpha=0.5, label='Min Variation 3')
plt.legend()
plt.savefig('variation_3_code22.png')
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
plt.savefig('Mean+-2std_Eigenvector_3_code22.png')
plt.close()