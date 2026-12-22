# LG beam and optical forces

from math import factorial
import numpy as np
from scipy.special import genlaguerre
from scipy.constants import epsilon_0, c

import config

k = 2 * np.pi * config.N_WATER / config.WAVELENGTH


def rayleigh_range(w0):
    return k * w0**2 / 2


def beam_width(z, w0):
    return w0 * np.sqrt(1 + (z / rayleigh_range(w0))**2)


def gouy_phase(z, p, l, w0):
    return (2 * p + abs(l) + 1) * np.arctan(z / rayleigh_range(w0))


def lg_mode(x, y, z, p, l, w0):
    # normalised so that the integral of |u|^2 is 1
    r2 = x**2 + y**2
    phi = np.arctan2(y, x)
    zR = rayleigh_range(w0)
    w = beam_width(z, w0)
    s = 2 * r2 / w**2
    C = np.sqrt(2 * factorial(p) / (np.pi * factorial(p + abs(l))))
    amplitude = C / w * s**(abs(l) / 2) * genlaguerre(p, abs(l))(s) * np.exp(-r2 / w**2)
    curvature = k * r2 * z / (2 * (z**2 + zR**2))
    return amplitude * np.exp(1j * (l * phi + curvature - gouy_phase(z, p, l, w0)))


def ring_radius(l, w0):
    return w0 * np.sqrt(abs(l) / 2)


def propagate(u, z, dx):
    # paraxial propagation with the FFT
    f = 2 * np.pi * np.fft.fftfreq(len(u), dx)
    kx, ky = np.meshgrid(f, f)
    H = np.exp(-1j * (kx**2 + ky**2) * z / (2 * k))
    return np.fft.ifft2(np.fft.fft2(u) * H)


def polarizability(a, n):
    m2 = (n / config.N_WATER)**2
    alpha0 = 4 * np.pi * epsilon_0 * config.N_WATER**2 * a**3 * (m2 - 1) / (m2 + 2)
    return alpha0 / (1 - 1j * k**3 * alpha0 / (6 * np.pi * epsilon_0 * config.N_WATER**2))


def force_table(p, l, w0, P, a, n):
    # potential, radial and azimuthal force at z = 0
    r = np.linspace(0, 6 * w0 * np.sqrt(2 * p + abs(l) + 1), 20001)
    alpha = polarizability(a, n)
    E2 = 2 * P / (config.N_WATER * c * epsilon_0) * np.abs(lg_mode(r, 0, 0, p, l, w0))**2
    U = -alpha.real * E2 / 4
    Fr = -np.gradient(U, r)
    Fphi = np.zeros(len(r))
    Fphi[1:] = alpha.imag * E2[1:] * l / (2 * r[1:])
    return {"r": r, "U": U, "Fr": Fr, "Fphi": Fphi}
