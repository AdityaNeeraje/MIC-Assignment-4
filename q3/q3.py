import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat


def preshape(x):
    x = np.asarray(x, dtype=float)
    x = x - x.mean(axis=0, keepdims=True)
    return x / np.linalg.norm(x)


def rotation(x, y):
    u, _, vt = np.linalg.svd(x.T @ y)
    r = u @ vt
    if np.linalg.det(r) < 0:
        u[:, -1] *= -1
        r = u @ vt
    return r


def align(x, y):
    z = x @ rotation(x, y)
    return z, np.linalg.norm(z - y)


def init_mean(shapes):
    ref = shapes[0]
    aligned = [align(s, ref)[0] for s in shapes]
    return preshape(np.mean(np.stack(aligned), axis=0))


def weiszfeld(shapes, z, tol=1e-8, max_iter=200, eps=1e-8):
    y = z.copy()
    for _ in range(max_iter):
        d = np.array([np.linalg.norm(y - s) for s in shapes])
        if np.any(d < eps):
            return preshape(shapes[np.argmin(d)])
        w = 1.0 / d
        y_new = sum(wi * si for wi, si in zip(w, shapes)) / w.sum()
        if np.linalg.norm(y_new - y) < tol:
            return preshape(y_new)
        y = y_new
    return preshape(y)


def mean_l2(shapes, tol=1e-8, max_iter=200):
    z = init_mean(shapes)
    for _ in range(max_iter):
        aligned = [align(s, z)[0] for s in shapes]
        z_new = preshape(np.mean(np.stack(aligned), axis=0))
        if np.linalg.norm(z_new - z) < tol:
            z = z_new
            break
        z = z_new
    pairs = [align(s, z) for s in shapes]
    return z, [p[0] for p in pairs]


def mean_l1(shapes, tol=1e-8, max_iter=300):
    z = init_mean(shapes)
    for _ in range(max_iter):
        aligned = [align(s, z)[0] for s in shapes]
        z_new = weiszfeld(aligned, z, tol=tol)
        if np.linalg.norm(z_new - z) < tol:
            z = z_new
            break
        z = z_new
    pairs = [align(s, z) for s in shapes]
    return z, [p[0] for p in pairs]


def load_shapes(path):
    raw = loadmat(path, squeeze_me=True, struct_as_record=False)["pointsets"]
    if isinstance(raw, np.ndarray) and raw.dtype != object:
        if raw.ndim == 3:
            axis = list(raw.shape).index(2)
            raw = np.moveaxis(raw, axis, -1)
            if raw.shape[0] < raw.shape[1]:
                raw = np.transpose(raw, (1, 0, 2))
            shapes = [raw[i].astype(float) for i in range(raw.shape[0])]
        elif raw.ndim == 2:
            shapes = [raw.astype(float) if raw.shape[1] == 2 else raw.T.astype(float)]
        else:
            raise ValueError("Unsupported pointsets shape")
    else:
        shapes = []
        for item in np.asarray(raw, dtype=object).ravel():
            a = np.asarray(item, dtype=float)
            shapes.append(a if a.shape[1] == 2 else a.T)
    return shapes, [preshape(s) for s in shapes]


def draw(ax, shapes, title, mean=None):
    for s in shapes:
        c = np.vstack([s, s[0]])
        ax.plot(c[:, 0], c[:, 1], color="tab:blue", alpha=0.35, linewidth=1)
    if mean is not None:
        m = np.vstack([mean, mean[0]])
        ax.plot(m[:, 0], m[:, 1], color="crimson", linewidth=3)
    ax.set_title(title)
    ax.set_aspect("equal", adjustable="box")
    ax.grid(True, linestyle="--", alpha=0.2)


def show_results(raw_shapes, aligned_shapes, mean_shape, title):
    fig, ax = plt.subplots(1, 2, figsize=(12, 5))
    draw(ax[0], raw_shapes, f"{title}: original pointsets")
    draw(ax[1], aligned_shapes, f"{title}: aligned pointsets and mean", mean_shape)
    fig.tight_layout()
    fig.savefig(f"./q3/output/{title}.png")


def distances_to_mean(shapes, mean_shape):
    return np.array([align(s, mean_shape)[1] for s in shapes])


def print_comparison(shapes, z2, z1):
    d_l2 = distances_to_mean(shapes, z2)
    d_l1 = distances_to_mean(shapes, z1)

    print("For L2 mean (sum of squared Procrustes distances estimator):")
    # print("Distances:", d_l2)
    print("Sum of distances:", np.sum(d_l2))
    print("Sum of squared distances:", np.sum(d_l2 ** 2))
    print("Mean distance:", np.mean(d_l2))
    print("Median distance:", np.median(d_l2))
    print("Max distance:", np.max(d_l2))

    print("\nFor L1 mean (sum of Procrustes distances estimator):")
    # print("Distances:", d_l1)
    print("Sum of distances:", np.sum(d_l1))
    print("Sum of squared distances:", np.sum(d_l1 ** 2))
    print("Mean distance:", np.mean(d_l1))
    print("Median distance:", np.median(d_l1))
    print("Max distance:", np.max(d_l1))

    print("L2 objective evaluated at L2 mean:", np.sum(d_l2 ** 2))
    print("L2 objective evaluated at L1 mean:", np.sum(d_l1 ** 2))
    print("L1 objective evaluated at L2 mean:", np.sum(d_l2))
    print("L1 objective evaluated at L1 mean:", np.sum(d_l1))

    print("\n===== LARGEST DISTANCES =====\n")
    print("Largest 5 distances to L2 mean:", np.sort(d_l2)[-5:])
    print("Largest 5 distances to L1 mean:", np.sort(d_l1)[-5:])


def main():
    path = "./data/robustShapeMean2D.mat"
    raw_shapes, shapes = load_shapes(path)

    z2, a2 = mean_l2(shapes)
    z1, a1 = mean_l1(shapes)

    show_results(raw_shapes, a2, z2, "Sum of squared Procrustes distances")
    show_results(raw_shapes, a1, z1, "Sum of Procrustes distances")

    print_comparison(shapes, z2, z1)


if __name__ == "__main__":
    main()