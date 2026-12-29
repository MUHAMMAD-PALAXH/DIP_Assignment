"""Command-line image restoration application (for the practical demonstration).

Examples:
    python app.py --noise gaussian --sigma 20 --size 5
    python app.py --noise saltpepper --density 0.1 --size 3
    python app.py --image images/coins.png --noise gaussian
"""
import argparse
import os

import numpy as np
from PIL import Image

import restoration as r


def main():
    ap = argparse.ArgumentParser(description="Add noise and restore a grayscale image")
    ap.add_argument("--image", default="images/camera.png")
    ap.add_argument("--noise", choices=["gaussian", "saltpepper"], default="gaussian")
    ap.add_argument("--sigma", type=float, default=20.0)
    ap.add_argument("--density", type=float, default=0.05)
    ap.add_argument("--size", type=int, choices=[3, 5, 7, 9], default=3)
    ap.add_argument("--out", default="results/app")
    args = ap.parse_args()

    clean = np.array(Image.open(args.image).convert("L"))
    if args.noise == "gaussian":
        noisy = r.add_gaussian_noise(clean, sigma=args.sigma)
    else:
        noisy = r.add_salt_pepper_noise(clean, density=args.density)

    # The clean image is available in this experiment, so the noise variance is exact.
    noise_var = float(np.var(noisy.astype(float) - clean.astype(float)))

    os.makedirs(args.out, exist_ok=True)
    Image.fromarray(noisy).save(os.path.join(args.out, "noisy.png"))
    print(f"{'Image':18s}{'MSE':>10s}{'PSNR (dB)':>12s}")
    print(f"{'Noisy':18s}{r.mse(clean, noisy):10.2f}{r.psnr(clean, noisy):12.2f}")
    for name, out in r.restore_all(noisy, noise_var, args.size).items():
        Image.fromarray(out).save(os.path.join(args.out, name.lower().replace(" ", "_") + ".png"))
        print(f"{name:18s}{r.mse(clean, out):10.2f}{r.psnr(clean, out):12.2f}")
    print("Saved images to", args.out)


if __name__ == "__main__":
    main()
