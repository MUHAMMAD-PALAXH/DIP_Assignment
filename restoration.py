"""Chapter 05 - Image restoration: noise models, spatial filters and metrics.

All filtering algorithms are written from scratch. NumPy is used only for
array handling and basic arithmetic (no cv2.blur, scipy.ndimage, etc.).
"""
import numpy as np


# ---------- Noise models ----------
def add_gaussian_noise(image, mean=0.0, sigma=20.0, seed=42):
    """g = f + n, where n ~ N(mean, sigma^2). Result is clipped to [0, 255]."""
    rng = np.random.default_rng(seed)
    noise = rng.normal(mean, sigma, image.shape)
    noisy = image.astype(np.float64) + noise
    return np.clip(np.rint(noisy), 0, 255).astype(np.uint8)


def add_salt_pepper_noise(image, density=0.05, seed=42):
    """A fraction density/2 of pixels becomes 0 (pepper), density/2 becomes 255 (salt)."""
    rng = np.random.default_rng(seed)
    r = rng.random(image.shape)
    noisy = image.copy()
    noisy[r < density / 2] = 0
    noisy[(r >= density / 2) & (r < density)] = 255
    return noisy


# ---------- Padding and sliding window ----------
def reflect_pad(image, p):
    """Mirror p rows/columns at every border (edge pixel is not repeated)."""
    rows, cols = image.shape

    def mirror(i, n):
        if i < 0:
            return -i
        if i >= n:
            return 2 * n - 2 - i
        return i

    row_idx = [mirror(i, rows) for i in range(-p, rows + p)]
    col_idx = [mirror(j, cols) for j in range(-p, cols + p)]
    return image[np.ix_(row_idx, col_idx)]


def sliding_filter(image, size, operation):
    """Apply operation(window, centre_pixel) to every size x size neighbourhood."""
    if size % 2 == 0:
        raise ValueError("Window size must be odd")
    padded = reflect_pad(image.astype(np.float64), size // 2)
    rows, cols = image.shape
    output = np.zeros((rows, cols))
    for i in range(rows):
        for j in range(cols):
            window = padded[i:i + size, j:j + size]
            output[i, j] = operation(window, float(image[i, j]))
    return np.clip(np.rint(output), 0, 255).astype(np.uint8)


# ---------- Restoration filters ----------
def arithmetic_mean_filter(image, size=3):
    """f(x,y) = (1/mn) * sum of g(s,t) over the window."""
    return sliding_filter(image, size, lambda w, g: w.sum() / w.size)


def geometric_mean_filter(image, size=3):
    """f(x,y) = (product of g(s,t))^(1/mn), computed with logs to avoid overflow."""
    def operation(w, g):
        if w.min() == 0:          # one zero makes the whole product zero
            return 0.0
        return np.exp(np.log(w).sum() / w.size)
    return sliding_filter(image, size, operation)


def median_filter(image, size=3):
    """f(x,y) = middle value of the sorted window values."""
    def operation(w, g):
        values = sorted(w.ravel().tolist())
        return values[len(values) // 2]
    return sliding_filter(image, size, operation)


def adaptive_local_filter(image, noise_variance, size=7):
    """f = g - (noise_var / local_var) * (g - local_mean), ratio limited to 1."""
    def operation(w, g):
        local_mean = w.sum() / w.size
        local_var = ((w - local_mean) ** 2).sum() / w.size
        if noise_variance == 0:
            return g
        if local_var <= noise_variance:
            ratio = 1.0
        else:
            ratio = noise_variance / local_var
        return g - ratio * (g - local_mean)
    return sliding_filter(image, size, operation)


# ---------- Evaluation ----------
def mse(original, test):
    """Mean squared error. Cast to float first so uint8 subtraction cannot wrap."""
    diff = original.astype(np.float64) - test.astype(np.float64)
    return float(np.mean(diff ** 2))


def psnr(original, test, peak=255.0):
    """Peak signal-to-noise ratio in dB."""
    error = mse(original, test)
    return float("inf") if error == 0 else float(10 * np.log10(peak ** 2 / error))


def histogram(image):
    """Count the pixels at each of the 256 grey levels."""
    counts = np.zeros(256, dtype=np.int64)
    for value in image.ravel().tolist():
        counts[value] += 1
    return counts


FILTER_NAMES = ["Arithmetic Mean", "Geometric Mean", "Median", "Adaptive Local"]


def restore_all(noisy, noise_variance, size):
    """Run all four filters with the same window size."""
    return {
        "Arithmetic Mean": arithmetic_mean_filter(noisy, size),
        "Geometric Mean": geometric_mean_filter(noisy, size),
        "Median": median_filter(noisy, size),
        "Adaptive Local": adaptive_local_filter(noisy, noise_variance, size),
    }
