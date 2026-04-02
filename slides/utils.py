from itertools import chain, combinations_with_replacement
from typing import Callable, NamedTuple, Tuple

import diffrax
import numpy as np
from jax import numpy as jnp
from jax.lax import cond
from jax.random import PRNGKey, key, normal, split, uniform
from jax.scipy.linalg import expm


def multisine(
    prng: PRNGKey,
    f0: float,
    fmax: float,
    nf: int,
) -> Callable:
    """Generate Multisine

    Factory for consistent multisine generation which provides a deterministic
    closure with fixed random phases and frequency spacings.

    Args:
        prng (PRNGKey): prng key
        f0 (float): start frequency
        fmax (float): end frequency
        nf (int): number of frequencies

    Returns:
        Callable: multisine callable t (T, 1) or (T, ) -> y (T, )
    """

    _, prng = split(prng)
    phi = 2 * jnp.pi * uniform(prng, (1, nf))  # (1, nf)
    freqs = jnp.linspace(f0, fmax, nf)[None]  # (1, nf)

    def _multisine(t: jnp.ndarray) -> jnp.ndarray:
        return jnp.sin(jnp.atleast_2d(t.squeeze()).T * freqs + phi).sum(1) / nf

    return _multisine


def van_loan(
    F,
    L=None,
    q=None,
    G=None,
    dt=1.0,
) -> (
    jnp.ndarray  # A
    | Tuple[jnp.ndarray, jnp.ndarray]  # A and B or A and Q
    | Tuple[jnp.ndarray, jnp.ndarray, jnp.ndarray]  # A, B and Q
):
    Dx = F.shape[0]
    Du = G.shape[1]

    if G is None:
        if L is None:
            # Autonomous & deterministic
            return expm(dt * F)
        else:
            # Autonomous SDE
            A = jnp.block([[F, L @ q @ L.T], [jnp.zeros_like(F), -F.T]])
            Phi = expm(dt * A)
            return Phi[:Dx, Dx], Phi[:Dx, Dx:] @ Phi[:Dx, :Dx].T
    else:
        if L is None:
            # Driven & deterministic
            A = jnp.block([[F, G], [jnp.zeros((Du, Dx + Du))]])
            Phi = expm(dt * A)
            return Phi[:Dx, :Dx], Phi[:Dx, Dx:]
        else:
            # Driven & stochastic
            A = jnp.block(
                [
                    [F, L @ q @ L.T, jnp.zeros((Dx, Dx + Du))],
                    [jnp.zeros((Dx, 3 * Dx)), -F.T],
                    [jnp.zeros((Dx, 2 * Dx)), F, G],
                    [jnp.zeros((Du, 3 * Dx + Du))],
                ]
            )
            Phi = expm(dt * A)
            return (
                Phi[:Dx, :Dx],
                Phi[2 * Dx : 3 * Dx, 3 * Dx :],
                Phi[:Dx, Dx : 2 * Dx] @ Phi[:Dx, :Dx].T,
            )


def sim_linear_osc(
    t: jnp.ndarray,
    wn: float,
    zeta: float,
    u: Callable,  # return jnp.array([[u(t)]])
    y0=jnp.array([0.0, 0.0]),
):
    # Simple linear oscillator
    F = jnp.array([[0, 1], [-(wn**2), -2 * wn * zeta]])
    G = jnp.array([[0.0, 1.0]]).T

    def lin_sys(t, y, args):
        return F @ y + G @ u(t)

    tend = t[-1]
    term = diffrax.ODETerm(lin_sys)
    solver = diffrax.Dopri5()
    saveat = diffrax.SaveAt(ts=t)
    sol = diffrax.diffeqsolve(
        term,
        solver,
        dt0=0.0005,
        t0=0.0,
        t1=tend,
        y0=y0,
        saveat=saveat,
        max_steps=int(1e6),
    )

    return sol


class Duffing(NamedTuple):
    m: float
    c: float
    k: float
    k3: float


def sim_duffing(
    t: jnp.ndarray,
    props: Duffing,
    u: Callable,
    y0: jnp.ndarray = jnp.array([0.0, 0.0]),
):

    def ode_field(t, y, args):
        dy = jnp.array(
            [
                y[1],
                (
                    u(t).squeeze()
                    - y[0] * props.k
                    - y[1] * props.c
                    - y[0] ** 3 * props.k3
                )
                / props.m,
            ]
        )
        return dy

    tend = t[-1]
    term = diffrax.ODETerm(ode_field)
    solver = diffrax.Dopri5()
    saveat = diffrax.SaveAt(ts=t)
    sol = diffrax.diffeqsolve(
        term,
        solver,
        dt0=0.0005,
        t0=0.0,
        t1=tend,
        y0=y0,
        saveat=saveat,
        max_steps=int(1e6),
    )

    return sol


def block_hankel(Y: np.ndarray, lags: int):
    """Construct a block Hankel matrix.

    For a (d,T) input signal and k lags, the block Hankel is given by:

    [[Y[0, 0],   Y[1, 0],   Y[2, 0],   ..., Y[N-k, 0]]
     [Y[0, 1],   Y[1, 1],   Y[2, 1],   ..., Y[N-k, 1]]
     ...
     [Y[0, d],   Y[1, d],   Y[2, d],   ..., Y[N-k, d]]
     ...
     [Y[1, 0],   Y[2, 0],   Y[3, 0],   ..., Y[N-k+1, 0]]
     [Y[1, 1],   Y[2, 1],   Y[3, 1],   ..., Y[N-k+1, 1]]
     [Y[1, d],   Y[2, d],   Y[3, d],   ..., Y[N-k+1, d]]
     ...
     [Y[k, 0], Y[k-1, 0], Y[k-2, 0],   ..., Y[N, 0]]
     [Y[k, 1], Y[k-1, 1], Y[k-2, 1],   ..., Y[N, 1]]
     ...
     [Y[k, d], Y[k-1, d], Y[k-2, d],   ..., Y[N, d]]]

    Args:
        Y (np.ndarray): input signal either 1D (T,) or 2D (d,T)
        lags (int): Number of lags (number of block rows) in the Hankel matrix

    Returns:
        H : np.ndarray
        Block Hankel martix of input Y with n lags with shape (k*d, N)
    """

    # Handle the 1D case.
    # if len(Y.shape) == 1:
    #     Y = Y[None, :]
    Y = np.atleast_2d(Y)

    # Initialise Hankel matrix
    d, T = Y.shape
    N = T - lags + 1
    H = np.zeros((d * lags, N))

    # Build hankel matrix sequentially in time
    for idx in range(lags):
        H[idx * d : (idx * d) + d, :] = Y[:, idx : (idx + N)]

    return H


def multinomial(X, n):
    X = X.reshape(X.shape[0], -1)
    return jnp.array([X[:, i].prod(-1) for i in multicomb(jnp.arange(X.shape[1]), n)]).T


def multicomb(iterable, r, empty=False):
    s = list(iterable)
    gen = chain.from_iterable(combinations_with_replacement(s, r) for r in range(r + 1))
    if not empty:
        _ = gen.__next__()  # exclude empty set
    return gen


def monomials(X, n):
    return jnp.hstack([multinomial(xx, n) for xx in X.T])
