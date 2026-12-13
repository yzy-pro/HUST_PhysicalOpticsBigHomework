"""Independent lossless full-vector Yee eigenproblem for the Wang cross-section.

Lengths are in nm. z propagation; Ex and Ey are tangential edge fields on a
nonuniform rectangular mesh. Conducting outer box, NOT a radiation/PML solver.
"""

import itertools
from dataclasses import dataclass

import numpy as np
from scipy.sparse import diags, eye, hstack, kron, vstack
from scipy.sparse.linalg import eigs


@dataclass
class Solution:
    x: np.ndarray  # cell boundaries
    y: np.ndarray
    index: np.ndarray  # cell-centered [y,x]
    neff: np.ndarray
    fields: np.ndarray  # [mode, component, y, x] cell-centered
    residual: np.ndarray
    wavelength: float

    @property
    def half_beat_um(self):
        return self.wavelength / (2000 * (self.neff[0] - self.neff[1]))

    def angles(self):
        area = np.outer(np.diff(self.y), np.diff(self.x))
        ix, iy = np.sum(self.fields**2 * (area * self.index), axis=(-2, -1)).T
        return (
            np.degrees(np.arctan2(ix, iy)),
            np.degrees(np.arctan2(np.sqrt(ix), np.sqrt(iy))),
        )


def axis(edges, step, box):
    """Conform to all material boundaries. Grade the outer silica only."""
    lo, hi = edges[0], edges[-1]
    right = (box + lo + hi) / 2
    if hi - lo >= box or step <= 0 or min(np.diff(edges)) <= 0:
        raise ValueError("Invalid box, mesh or region thickness")
    interior = [
        np.linspace(a, b, int(np.ceil((b - a) / step)), endpoint=False)
        for a, b in itertools.pairwise(edges)
    ]
    pad = [0.0]
    while hi + pad[-1] < right:
        pad.append(pad[-1] + min(step * 1.12 ** len(pad), 60.0))
    pad = np.array(pad) * ((right - hi) / pad[-1])
    return np.concatenate([lo - pad[:0:-1], *interior, hi + pad])


def geometry(p, step, box, *, w=None, h1=None, ts1=None, ts2=None, port=False):
    if p["removed_corner"] != "upper_right":
        raise ValueError("Only upper-right removal is implemented")
    w = p["wire_side_nm"] if w is None else w
    h1 = w if h1 is None else h1
    s = p["horizontal_slot_thickness_nm"] if ts1 is None else ts1
    t = p["vertical_slot_thickness_nm"] if ts2 is None else ts2
    x = axis([-w - t / 2, -t / 2, t / 2, w + t / 2], step, box)
    y = axis([0, w, w + s, w + s + h1], step, box)
    xc = ((x[:-1] + x[1:]) / 2)[None, :]
    yc = ((y[:-1] + y[1:]) / 2)[:, None]
    lower = (yc > 0) & (yc < w)
    upper = (yc > w + s) & (yc < w + s + h1)
    columns = (np.abs(xc) > t / 2) & (np.abs(xc) < t / 2 + w)
    mask = columns & (lower | (upper & (port | (xc < 0))))
    return x, y, np.where(mask, p["n_si"], p["n_sio2"])


def derivatives(d):
    # G: interior node -> cell (zero boundary values); D: cell -> interior node.
    n = len(d)
    diff = diags([-np.ones(n - 1), np.ones(n - 1)], [0, 1], shape=(n - 1, n))
    return -diags(1 / d) @ diff.T, diags(2 / (d[1:] + d[:-1])) @ diff


def operator(x, y, eps, wavelength):
    """A Et = neff² Et, from curl curl E and div(epsilon E)=0."""
    dx, dy = np.diff(x), np.diff(y)
    nx, ny = len(dx), len(dy)
    gx, dx_op = derivatives(dx)
    gy, dy_op = derivatives(dy)

    # Dual-cell averages of permittivity for Ex, Ey and Ez.
    def avg(a, d):
        return (a[:, :-1] * d[:-1] + a[:, 1:] * d[1:]) / (d[:-1] + d[1:])

    eps_x, eps_y = avg(eps.T, dy).T, avg(eps, dx)
    eps_z = avg(eps_x, dx)
    et = diags(np.concatenate([eps_x.ravel(), eps_y.ravel()]))
    grad = vstack([kron(eye(ny - 1), gx), kron(gy, eye(nx - 1))], format="csr")
    div = hstack([kron(eye(ny - 1), dx_op), kron(dy_op, eye(nx - 1))], format="csr")
    curl = hstack([-kron(gy, eye(nx)), kron(eye(ny), gx)], format="csr")
    rot = vstack([-kron(dy_op, eye(nx)), kron(eye(ny), dx_op)], format="csr")
    a = grad @ diags(1 / eps_z.ravel()) @ div @ et + rot @ curl
    return (et + a * (wavelength / (2 * np.pi)) ** 2).tocsc()


def solve(p, step, box=3000, *, shift_index=2.5, **dims):
    x, y, index = geometry(p, step, box, **dims)
    wl = p["wavelength_nm"]
    a = operator(x, y, index**2, wl)
    # A deterministic, nonsymmetric seed excites both symmetry classes.
    values, vectors = eigs(
        a,
        k=2,
        sigma=shift_index**2,
        which="LM",
        tol=1e-10,
        v0=np.random.default_rng(42).normal(size=a.shape[0]),
    )
    order = np.argsort(values.real)[::-1]
    values, vectors = values[order], vectors[:, order]
    if np.max(abs(values.imag)) > 1e-7 or not np.all(
        (p["n_sio2"] ** 2 < values.real) & (values.real < p["n_si"] ** 2)
    ):
        raise ValueError(f"Expected two real guided modes, got neff²={values}")
    values, vectors = values.real, vectors.real
    residual = np.linalg.norm(a @ vectors - values * vectors, axis=0) / (
        values * np.linalg.norm(vectors, axis=0)
    )
    if np.max(residual) > 1e-6:
        raise ValueError(f"Large eigenpair residual: {residual}")
    ny, nx = index.shape
    split = (ny - 1) * nx
    ex = np.pad(vectors[:split].T.reshape(2, ny - 1, nx), ((0, 0), (1, 1), (0, 0)))
    ey = np.pad(vectors[split:].T.reshape(2, ny, nx - 1), ((0, 0), (0, 0), (1, 1)))
    fields = np.stack(
        [(ex[:, 1:] + ex[:, :-1]) / 2, (ey[:, :, 1:] + ey[:, :, :-1]) / 2], axis=1
    )
    return Solution(x, y, index, np.sqrt(values), fields, residual, wl)
