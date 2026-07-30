import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm

def generate_fractal(width, height, fractal_type='mandelbrot', max_iter=80, seed=None):
    np.random.seed(seed)
    if fractal_type == 'mandelbrot':
        xlim = np.random.uniform(-2.2, -1.0), np.random.uniform(0.5, 1.2)
        ylim = np.random.uniform(-1.5, -0.6), np.random.uniform(0.6, 1.5)
        xs = np.linspace(*xlim, width)
        ys = np.linspace(*ylim, height)
        X, Y = np.meshgrid(xs, ys)
        Z = X + 1j * Y
        C = Z.copy()
        mask = np.zeros(Z.shape, dtype=np.int32)
        for i in range(max_iter):
            Z = Z**2 + C
            mask += (np.abs(Z) < 10)
        img = np.log(mask + 1)
    else:  # Julia set
        c = np.random.uniform(-0.8, 0.8) + 1j * np.random.uniform(-0.8, 0.8)
        xs = np.linspace(-1.5, 1.5, width)
        ys = np.linspace(-1.5, 1.5, height)
        X, Y = np.meshgrid(xs, ys)
        Z = X + 1j * Y
        mask = np.zeros(Z.shape, dtype=np.int32)
        for i in range(max_iter):
            Z = Z**2 + c
            mask += (np.abs(Z) < 10)
        img = np.log(mask + 1)
    # Randomize color
    cmap = np.random.choice(['inferno', 'twilight', 'plasma', 'viridis', 'rainbow', 'gnuplot', 'cubehelix'])
    return img, cmap

def save_fractal_images(n_imgs, out_dir, width=640, height=480):
    os.makedirs(out_dir, exist_ok=True)
    for i in tqdm(range(n_imgs), desc="Generating fractals"):
        t = 'mandelbrot' if np.random.rand() < 0.5 else 'julia'
        img, cmap = generate_fractal(width, height, t, seed=np.random.randint(0, 100000))
        plt.imsave(os.path.join(out_dir, f"fractal_{i:04d}.png"), img, cmap=cmap)

# Example usage (uncomment to run):
save_fractal_images(7500, "/home/majo/datasets/vending_machine/fractal_backgrounds/", width=640, height=480)
