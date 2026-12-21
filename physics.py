# physics.py
# LG beams (scalar, paraxial) and the optical forces on a small dipole particle.
#
# Conventions:
#   time dependence exp(-i w t), beam goes along +z
#   E = A * u * exp(ikz), k = 2 pi n_m / lambda (wavenumber in the medium)
#   u is normalised so that the integral of |u|^2 is 1
#   A^2 = 2P / (n_m c eps0), so the intensity is I = P |u|^2
#
# LG_p^l mode:
#   u = C/w (sqrt(2) r/w)^|l| L_p^|l|(2r^2/w^2) exp(-r^2/w^2) exp(ikr^2/2R) exp(il phi) exp(-i(2p+|l|+1) psi)
#   C = sqrt(2 p! / (pi (p+|l|)!)),  w(z) = w0 sqrt(1+(z/zR)^2),  R(z) = z(1+(zR/z)^2)
#   psi(z) = arctan(z/zR),  zR = pi w0^2 n_m / lambda

from math import factorial
import numpy as np
from scipy.special import genlaguerre
from scipy.constants import epsilon_0, c

import config


class Beam:
    def __init__(self, w0, wavelength=config.WAVELENGTH, n_m=config.N_MEDIUM):
        self.w0 = w0
        self.wavelength = wavelength
        self.n_m = n_m
        self.k = 2 * np.pi * n_m / wavelength
        self.zR = np.pi * w0**2 * n_m / wavelength
        self.omega = 2 * np.pi * c / wavelength

    def w(self, z):
        return self.w0 * np.sqrt(1 + (z / self.zR)**2)

    def gouy(self, z):
        return np.arctan(z / self.zR)


def lg_mode(x, y, z, p, l, beam, include_gouy=True):
    # z has to be a number, x and y can be arrays
    r2 = x**2 + y**2
    phi = np.arctan2(y, x)
    w = beam.w(z)
    C = np.sqrt(2 * factorial(p) / (np.pi * factorial(p + abs(l))))
    s = 2 * r2 / w**2
    u = C / w * s**(abs(l) / 2) * genlaguerre(p, abs(l))(s) * np.exp(-r2 / w**2) * np.exp(1j * l * phi)
    if z != 0:
        R = z * (1 + (beam.zR / z)**2)
        u = u * np.exp(1j * beam.k * r2 / (2 * R))
    if include_gouy:
        u = u * np.exp(-1j * (2 * p + abs(l) + 1) * beam.gouy(z))
    return u


def ring_radius(l, w):
    # radius of the bright ring of LG_0^l
    return w * np.sqrt(np.abs(l) / 2)


def peak_intensity(l, w, P=1.0):
    # peak intensity of LG_0^l
    l = abs(l)
    if l == 0:
        return 2 * P / (np.pi * w**2)
    return 2 * P / (np.pi * w**2) * l**l * np.exp(-l) / factorial(l)


def second_moment_radius(p, l, w):
    return w * np.sqrt(2 * p + abs(l) + 1)


# ---- measurements on a beam on a grid ----

def power(u, dA):
    return np.sum(np.abs(u)**2) * dA


def overlap(u1, u2, dA):
    return np.sum(np.conj(u1) * u2) * dA


def measured_width(u, X, Y, dA):
    # W = sqrt(2 <r^2>)
    I = np.abs(u)**2
    tot = I.sum() * dA
    xc = (X * I).sum() * dA / tot
    yc = (Y * I).sum() * dA / tot
    r2 = (X - xc)**2 + (Y - yc)**2
    return np.sqrt(2 * (r2 * I).sum() * dA / tot)


def measured_ring_radius(u, x):
    # position of the max along +x, improved with a parabola through 3 points
    c = len(x) // 2
    I = np.abs(u[c, c:])**2
    xs = x[c:]
    i = np.argmax(I)
    if i == 0 or i == len(I) - 1:
        return xs[i]
    a, b, d = I[i - 1], I[i], I[i + 1]
    shift = 0.5 * (a - d) / (a - 2 * b + d)
    return xs[i] + shift * (xs[1] - xs[0])


def measured_oam(u, X, Y, dx):
    # OAM per photon = int u* (-i d/dphi) u / int |u|^2, with d/dphi = x d/dy - y d/dx
    # the derivatives are done with FFT
    n = u.shape[0]
    k = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    KX, KY = np.meshgrid(k, k)
    U = np.fft.fft2(u)
    dudx = np.fft.ifft2(1j * KX * U)
    dudy = np.fft.ifft2(1j * KY * U)
    Lu = -1j * (X * dudy - Y * dudx)
    return np.real(np.sum(np.conj(u) * Lu) / np.sum(np.abs(u)**2))


# ---- FFT propagation (angular spectrum) ----

def propagate(u0, z, dx, beam, exact=False):
    # paraxial: H = exp(-i (kx^2+ky^2) z / 2k)
    # exact:    H = exp(i (kz - k) z) with kz = sqrt(k^2 - kx^2 - ky^2), evanescent waves removed
    n = u0.shape[0]
    k = beam.k
    f = 2 * np.pi * np.fft.fftfreq(n, d=dx)
    KX, KY = np.meshgrid(f, f)
    kt2 = KX**2 + KY**2
    if exact:
        kz = np.sqrt((k**2 - kt2).astype(complex))
        H = np.where(kt2 < k**2, np.exp(1j * (kz - k) * z), 0)
    else:
        H = np.exp(-1j * kt2 * z / (2 * k))
    # the grid centre is in the middle, the FFT wants it at index 0
    U0 = np.fft.fft2(np.fft.ifftshift(u0))
    return np.fft.fftshift(np.fft.ifft2(U0 * H))


# ---- forces on a dipole particle ----
#   alpha0 = 4 pi eps0 n_m^2 a^3 (m^2-1)/(m^2+2),  m = n_p/n_m
#   alpha = alpha0 / (1 - i k^3 alpha0 / (6 pi eps0 n_m^2))   (radiative correction)
#   F = 1/4 Re(alpha) grad|E|^2  +  1/2 Im(alpha) |E|^2 grad(phase)
#   with g = conj(u) grad(u): Re g = 1/2 grad|u|^2 and Im g = |u|^2 grad(phase)
#   the exp(ikz) adds i k |u|^2 to g_z

def polarizability(a, n_p, beam):
    m2 = (n_p / beam.n_m)**2
    K = (m2 - 1) / (m2 + 2)
    alpha0 = 4 * np.pi * epsilon_0 * beam.n_m**2 * a**3 * K
    alpha = alpha0 / (1 - 1j * beam.k**3 * alpha0 / (6 * np.pi * epsilon_0 * beam.n_m**2))
    return alpha0, alpha


def cross_sections(alpha, beam):
    k = beam.k
    n2 = beam.n_m**2
    s_ext = k * np.imag(alpha) / (epsilon_0 * n2)
    s_sca = k**4 * np.abs(alpha)**2 / (6 * np.pi * epsilon_0**2 * n2**2)
    s_abs = s_ext - s_sca
    return s_ext, s_sca, s_abs


def field_squared(P, beam):
    # |A|^2, converts |u|^2 to |E|^2
    return 2 * P / (beam.n_m * c * epsilon_0)


def stokes_drag(a):
    return 6 * np.pi * config.VISCOSITY * a


def forces(x, y, z, p, l, beam, P, alpha):
    # returns gradient force, non-conservative force, potential U and the field u
    # the derivatives are central differences
    h = 1e-4 * beam.w0
    hz = 1e-4 * beam.zR
    u = lg_mode(x, y, z, p, l, beam)
    dudx = (lg_mode(x + h, y, z, p, l, beam) - lg_mode(x - h, y, z, p, l, beam)) / (2 * h)
    dudy = (lg_mode(x, y + h, z, p, l, beam) - lg_mode(x, y - h, z, p, l, beam)) / (2 * h)
    dudz = (lg_mode(x, y, z + hz, p, l, beam) - lg_mode(x, y, z - hz, p, l, beam)) / (2 * hz)
    gx = np.conj(u) * dudx
    gy = np.conj(u) * dudy
    gz = np.conj(u) * dudz + 1j * beam.k * np.abs(u)**2

    A2 = field_squared(P, beam)
    F_grad = [0.5 * alpha.real * gx.real * A2, 0.5 * alpha.real * gy.real * A2, 0.5 * alpha.real * gz.real * A2]
    F_nc = [0.5 * alpha.imag * gx.imag * A2, 0.5 * alpha.imag * gy.imag * A2, 0.5 * alpha.imag * gz.imag * A2]
    U = -0.25 * alpha.real * A2 * np.abs(u)**2
    return F_grad, F_nc, U, u
