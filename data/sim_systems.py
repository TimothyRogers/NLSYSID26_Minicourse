
import jax
import numpy as np
import jax.numpy as jnp
import diffrax
from jax.random import key, split, uniform
import matplotlib.pyplot as plt


def duffing_model(t, u, theta):
    # unpack our parameters
    m, c, k, k3 = theta

    # The duffing 2nd order ODE in state space format
    def duffing_ode(t, x, u):
        y, dy = x
        return jnp.array([dy, (-k * y + -c * dy - k3*y**3 + u(t)) / m])

    sol = diffrax.diffeqsolve(
        diffrax.ODETerm(duffing_ode),
        diffrax.Dopri5(), # adaptive 4/5 Runge-Kutta
        t0=t[0],
        t1=t[-1],
        dt0=1e-4,
        max_steps=int(1e6),
        y0=jnp.zeros(2), # assume zero IC
        args=u,
        saveat=diffrax.SaveAt(ts=t),
    )
    return {'y':sol.ys, 't':t, 'u':u(sol.ts)}


t_lin = jnp.linspace(0.0, 3.0, 301)
def u_lin(t):
    return 5.0 * jnp.sin(27.0 * t)
lin = duffing_model(t_lin, u_lin, [1, 0.6, 900, 0])
np.savez('linear.npz', **lin)

plt.figure()
plt.plot(lin['t'], lin['y'][:, 0])
# plt.plot(lin['t'], lin['u'])

t_duf = jnp.linspace(0.0, 3.0, 3001)  
nf = 1001
fmin, fmax = 50, 200
phi = 2 * jnp.pi * uniform(key(0), (1, nf))
freqs = jnp.linspace(fmin, fmax, nf)[None]
def u_duff(t):
    return 1000 * np.squeeze(jnp.sin(jnp.atleast_2d(jnp.array(t).squeeze()).T * freqs + phi).sum(1) / nf)

lin = duffing_model(t_duf, u_duff, [1.0, 20.0, 1e4, 1e9])
np.savez('duffing.npz', **lin)


plt.figure()
plt.plot(lin['t'], lin['y'][:, 0])
# plt.plot(lin['t'], lin['u'])