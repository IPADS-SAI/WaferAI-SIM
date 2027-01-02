#!/usr/bin/env python3
"""Can an optical writer keep a pattern in focus on an uneven slab?

Images a line pattern with Abbe's method: each point of the light source is imaged
separately and the intensities are added. Scalar light, ideal lens, no photoresist.
References: E. Abbe (1873); C. Mack, Fundamental Principles of Optical Lithography (2007).
"""
import argparse
from dataclasses import dataclass

import numpy as np

import slabmodel as m

MIN_CONTRAST = 0.4              # assumed limit for a printable image


@dataclass(frozen=True)
class Writer:
    name: str
    wavelength_nm: float
    na: float
    sigma_in: float             # source radii as a share of the lens aperture
    sigma_out: float
    half_pitch_nm: float


def rom_half_pitch_nm(node):
    """Half pitch needed if every ROM bit has one programmable site on a square grid."""
    return np.sqrt(1e12 / m.ROM_BITS_MM2[node]) / 2


def writers():
    return (Writer("Bench projector, 2 um", 405, 0.25, 0, 0.5, 2000),
            Writer("248 nm light, 65 nm fabric", 248, 0.60, 0.4, 0.8, rom_half_pitch_nm(65)),
            Writer("193 nm light, 28 nm fabric", 193, 0.75, 0.5, 0.9, rom_half_pitch_nm(28)))


def image(w, defocus_nm=0.0, points=64, source_grid=41):
    """Intensity across one period of equal lines and spaces."""
    pitch = 2 * w.half_pitch_nm
    s = np.linspace(-1, 1, source_grid) * max(w.sigma_out, 1e-9)
    sx, sy = np.meshgrid(s, s)
    r = np.hypot(sx, sy)
    keep = (r <= w.sigma_out + 1e-12) & (r >= w.sigma_in - 1e-12)
    sx, sy = sx[keep][:, None], sy[keep][:, None]
    step = w.wavelength_nm / (w.na * pitch)         # spacing of diffraction orders
    top = int(np.ceil((1 + w.sigma_out) / step))
    n = np.arange(-top, top + 1)
    amplitude = 0.5 * np.sinc(n / 2)
    rho2 = (n * step + sx) ** 2 + sy ** 2
    cosine = np.sqrt(np.clip(1 - w.na ** 2 * rho2, 0, 1))
    lens = (rho2 <= 1 + 1e-12) * np.exp(2j * np.pi * defocus_nm / w.wavelength_nm * cosine)
    x = np.arange(points) / points
    field = (lens * amplitude) @ np.exp(2j * np.pi * np.outer(n, x))
    return (np.abs(field) ** 2).mean(0)


def contrast(w, defocus_nm=0.0):
    i = image(w, defocus_nm)
    return float((i.max() - i.min()) / (i.max() + i.min())) if i.max() > 0 else 0.0


def focus_range_nm(w, limit=MIN_CONTRAST):
    """Total height range that stays printable, or 0 if the pattern never prints."""
    if contrast(w) < limit:
        return 0.0
    step = w.wavelength_nm / w.na ** 2 / 50
    z = step
    while contrast(w, z) >= limit and z < 1000 * step:
        z += step
    lo, hi = z - step, z
    for _ in range(20):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if contrast(w, mid) >= limit else (lo, mid)
    return 2 * lo


def surface_nm(size_mm=64, per_mm=4, rms_nm=1000.0, smooth_mm=20.0, seed=1):
    """Random smooth surface: Gaussian-correlated height with a set RMS."""
    n = size_mm * per_mm
    rng = np.random.default_rng(seed)
    f = np.fft.fftfreq(n, 1 / per_mm)
    fx, fy = np.meshgrid(f, f)
    shape = np.exp(-(np.pi * smooth_mm) ** 2 * (fx ** 2 + fy ** 2) / 2)
    z = np.fft.ifft2(np.fft.fft2(rng.normal(size=(n, n))) * shape).real
    return (z - z.mean()) / z.std() * rms_nm


def leftover_nm(z, field_mm, per_mm=4, level=True):
    """Height range left in each write field after focusing (and leveling) on it."""
    k = int(field_mm * per_mm)
    y, x = np.mgrid[:k, :k]
    plane = np.c_[np.ones(k * k), x.ravel(), y.ravel()]
    out = []
    for i in range(0, z.shape[0] - k + 1, k):
        for j in range(0, z.shape[1] - k + 1, k):
            h = z[i:i + k, j:j + k].ravel()
            if level:
                h = h - plane @ np.linalg.lstsq(plane, h, rcond=None)[0]
            out.append(np.ptp(h))
    return np.array(out)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    p.add_argument("--rms-um", type=float, default=1.0, help="RMS height of the surface")
    p.add_argument("--smooth-mm", type=float, default=20.0, help="correlation length of the surface")
    p.add_argument("--seed", type=int, default=1)
    a = p.parse_args()
    z = surface_nm(rms_nm=a.rms_um * 1000, smooth_mm=a.smooth_mm, seed=a.seed)
    print(f"Surface: {a.rms_um:g} um RMS, smooth over {a.smooth_mm:g} mm (assumed); "
          f"{np.ptp(z)/1000:.1f} um from lowest to highest point\n")
    fields = (16, 8, 4, 2)
    print(f"{'':<28}{'half':>7}{'':>10}{'focus':>9}  share of fields in focus, by field size")
    print(f"{'writer':<28}{'pitch':>7}{'contrast':>10}{'range':>9}  "
          + "".join(f"{f'{f} mm':>7}" for f in fields) + "   no scan, 8 mm")
    for w in writers():
        depth = focus_range_nm(w)
        cells = "".join(f"{(leftover_nm(z, f) <= depth).mean():>7.0%}" for f in fields)
        # without a scan the writer holds one height, the average of the whole surface
        k = 8 * 4
        blind = np.mean([np.abs(z[i:i + k, j:j + k]).max() <= depth / 2
                         for i in range(0, z.shape[0], k) for j in range(0, z.shape[1], k)])
        print(f"{w.name:<28}{w.half_pitch_nm:>4.0f} nm{contrast(w):>10.2f}{depth:>6.0f} nm  {cells}{blind:>12.0%}")


if __name__ == "__main__":
    main()
