r"""
# Autoregressive models: Motivation

The first type of NLSI model we will consider in this mini-course are (Nonlinear) autoregressive models. These models use a time-delay embedding to transform the problem of operator learning (learning a dynamical system) into static regression problem. 

Generally, auto-regressive (AR) models encompass an entire class of methods that generate predictions of future output variables given previous (or **lagged**) values. For example, we might want to predict the output state of a dynamical system at a future time $y_t$, given several past values of the systems state $y_{t-1}, y_{t-2}, \dots$ and inputs $u_{t}, u_{t-1}, \dots$.  

An intuitive example might be this: If I asked you what the weather was going to be like tomorrow without looking at a forecast, you might use your memory of what it was like during the week (and now) to extrapolate to a prediction.

The mathematical motivation for this approach is that for simple systems, we are able to derive such prediction equations directly from the equations of motion. Consider the linear system, described by the ODE,

$$
m\ddot{y} + c\dot{y} + ky = u(t)
$$

If we substitute finite difference equations for the derivatives,

$$
\dot{y} \approx \frac{y_t - y_{t-1}}{\Delta t}, \qquad \ddot{y} \approx \frac{y_t - 2y_{t-1} + y_{t-2}}{\Delta t^2}
$$

we obtain,

$$
m\frac{y_t - 2y_{t-1} + y_{t-2}}{\Delta t^2} + c\frac{y_t - y_{t-1}}{\Delta t} + ky_t = u_t
$$

Collecting the $y_t$ terms and solving explicitly gives,

$$
y_t = \frac{u_t\,\Delta t^2 + m(2y_{t-1} - y_{t-2}) + c\,\Delta t\, y_{t-1}}{m + c\,\Delta t + k\,\Delta t^2}
$$

Which is exactly a prediction about the future output of the dynamics given past values only!

Because we see that these models can be derived from equations of motion, we are interested in trying to learn them directly from data to describe systems for which we do not have analytical descriptions.

## A General formulation for autoregressive models

A convenient general representation of nonlinear auto-regressive models from an estimation point-of-view is to consider the NARX form which performs the explicit prediction of the the subsequent time point $\hat{y}_{t}$ as, 

$$
\hat{y}_{t} = \Phi(y_{t-1}, \ldots, y_{t-n_y}, u_t, \ldots, u_{t-n_u+1})
$$

where $\Phi$ is a static function (not changing in time) from the lagged inputs and outputs to the predictions, and where $n_u$ and $n_y$ refer to the number of lagged inputs and outputs respectively. 

This formulation has the advantage of transforming the system identification procedure into a static regression problem, to which many standard approaches can be applied. 

A convenient method of working with AR type models is to construct the Hankel matrix of lagged inputs and outputs,

$$
H= \begin{bmatrix}
    y_{t-1}   & \ldots & y_{t-n_y}   & u_t          & \ldots & u_{t-n_u +1} \\
    y_{t-2}   & \ldots & y_{t-n_y-1} & u_{t-1}      & \ldots & u_{t-n_u }   \\
    y_{t-3}   & \ldots & y_{t-n_y-2} & u_{t-2}      & \ldots & u_{t-n_u -1} \\
    \vdots    &        & \vdots      & \vdots       &        & \vdots       \\
    y_{t-N+p} &        & y_N         & u_{t-N+p-1}  &        & u_{N-1}      \\
\end{bmatrix}
$$

where $N$ is the total number of temporal points in the data and $p=\operatorname{max}(n_y, n_u)$.

In the above, each column of $H$ corresponds to a measured input or output, shifted by one time step.

This formulation allows one to express the prediction model as $y_t = \Phi(H_t)$.

Thus, we have transformed our NLSI into simply learning the (static) function $\Phi$.

---
Note that in the previous example of the linear system, after a little rearrangement, we can write,

$$
\Phi(H) = H\alpha
$$

with

$$
\alpha = \frac{1}{m + c\Delta t + k\Delta t^2}\begin{bmatrix} 2m + c\Delta t \\ -m \\ \Delta t^2 \end{bmatrix}
$$

and the Hankel matrix for this system (with $n_y=2$, $n_u=1$) contains the columns $[y_{t-1}, y_{t-2}, u_t]$.

So that all predictions over the dataset are given simultaneously by $\mathbf{y} = H\alpha$. Here $\alpha$ is known analytically from the physical parameters; in general it must be learned from data. 

Note also that in this example, our static function $\Phi$ is linear! (because our dynamics are linear). We are interested in nonlinear dynamics and so we will need nonlinear $\Phi$.
---

Immediately, some questions come up:
- How do we parameterise this unknown function? 
- How can we learn it from measured data? 
- How many lags do I need?

Answering these questions will be the focus of this section of the mini-course!

The remainder of the section is structured as follows:
- AR models and least-squares
    - least-squares recap!
    - ARX models 
    - Polynomial NARX models
    - FIR models
    - Lag selection
    - Tutorial session 1 + competition!
- Advanced NARX models
    - Gaussian process NARX 
    - MLP NARX
    - Tutorial session 2 + competition!


# Autoregressive models: least-squares

## Recap of ordinary and basis least-squares 

### OLS

Suppose we have a linear model with regressor matrix $H \in \mathbb{R}^{N \times d}$, unknown parameter vector $\boldsymbol{\alpha} \in \mathbb{R}^d$, and additive i.i.d. Gaussian noise,

$$
\mathbf{y} = H\boldsymbol{\alpha} + \boldsymbol{\varepsilon}, \qquad \varepsilon_i \overset{\text{iid}}{\sim} \mathcal{N}(0, \sigma^2)
$$

We are interested in the *maximum likelihood* estimate of $\boldsymbol{\alpha}$. Under this noise model each observation is independently distributed as $y_i \sim \mathcal{N}(H_i\boldsymbol{\alpha},\,\sigma^2)$, where $H_i$ is the $i$-th row of $H$, so the likelihood of the full dataset is,

$$
p(\mathbf{y} \mid \boldsymbol{\alpha}) = \prod_{i=1}^N \frac{1}{\sqrt{2\pi\sigma^2}} \exp\!\left(-\frac{(y_i - H_i\boldsymbol{\alpha})^2}{2\sigma^2}\right)
$$

Taking the log and dropping constants that do not depend on $\boldsymbol{\alpha}$,

$$
\log p(\mathbf{y} \mid \boldsymbol{\alpha}) = -\frac{1}{2\sigma^2}\|\mathbf{y} - H\boldsymbol{\alpha}\|_2^2 + \text{const}
$$

Maximising the log-likelihood with respect to $\boldsymbol{\alpha}$ is therefore equivalent to minimising the sum of squared residuals — hence the name: **least-squares**,

$$
\hat{\boldsymbol{\alpha}} = \underset{\boldsymbol{\alpha}}{\arg\min}\;\|\mathbf{y} - H\boldsymbol{\alpha}\|_2^2
$$

**Matrix solution.** Expanding the objective,

$$
\|\mathbf{y} - H\boldsymbol{\alpha}\|_2^2 = \mathbf{y}^T\mathbf{y} - 2\boldsymbol{\alpha}^T H^T\mathbf{y} + \boldsymbol{\alpha}^T H^T H\boldsymbol{\alpha}
$$

Setting the gradient to zero,

$$
\nabla_{\boldsymbol{\alpha}}\|\mathbf{y} - H\boldsymbol{\alpha}\|_2^2 = -2H^T\mathbf{y} + 2H^T H\boldsymbol{\alpha} = \mathbf{0}
$$

gives the **normal equations** $H^TH\,\hat{\boldsymbol{\alpha}} = H^T\mathbf{y}$, and provided $H$ has full column rank, the closed-form OLS estimate,

$$
\hat{\boldsymbol{\alpha}} = (H^T H)^{-1} H^T \mathbf{y}
$$

which is the formula we will use throughout. 

"""

import numpy as np
import matplotlib.pyplot as plt

rng = np.random.default_rng(0)

# ground truth: y = alpha_0 + alpha_1 * x  (intercept + slope)
alpha_true = np.array([0.5, 2.5])
sigma = 0.3

# generate data
N = 100
x = np.linspace(0, 1, N)
H = np.column_stack([np.ones(N), x])  # regressor matrix  (N x 2)
y = H @ alpha_true + rng.normal(0, sigma, N)  # y = H alpha + eps

# OLS: alpha_hat = (H^T H)^{-1} H^T y
alpha_hat = np.linalg.solve(H.T @ H, H.T @ y)
print(f"true alpha = {alpha_true},  estimated alpha = {alpha_hat.round(4)}")

# plot
fig, ax = plt.subplots()
ax.scatter(x, y, s=5, alpha=0.5, label="noisy data")
ax.plot(x, H @ alpha_true, "C0--", label="true")
ax.plot(x, H @ alpha_hat, "C1-", label="OLS fit")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
plt.show()

"""

### Basis least squares

All of the above is still only for linear models. In order to learn nonlinear functions $\Phi$ we need to go further. The key trick is to apply a nonlinear **feature map** $\phi$ to the inputs before doing least squares. If we define,

$$
\boldsymbol{\phi}(x) = \begin{bmatrix} 1 \\ x \\ x^2 \\ \vdots \\ x^p \end{bmatrix}
$$

then the feature matrix $\Phi \in \mathbb{R}^{N \times (p+1)}$ has rows $\boldsymbol{\phi}(x_i)^T$, and the model,

$$
\mathbf{y} = \Phi\,\boldsymbol{\alpha} + \boldsymbol{\varepsilon}
$$

is nonlinear in $x$ but still **linear in $\boldsymbol{\alpha}$**. 

This means that we can apply the OLS formula derived above directly,

$$
\hat{\boldsymbol{\alpha}} = (\Phi^T \Phi)^{-1} \Phi^T \mathbf{y}
$$

The same idea extends to any fixed basis (Fourier, radial basis functions, etc.) and, crucially, to functions of the Hankel matrix rows $H_t$.

"""

rng = np.random.default_rng(1)


# ground truth nonlinear function
def f_true(x):
    return 1.0 - 4.0 * x - 2.0 * x**2 + 8.0 * x**3 + 3.0 * x**4 - 6.0 * x**5


sigma = 0.2

N = 80
x = np.linspace(-1, 1, N)
y = f_true(x) + rng.normal(0, sigma, N)

# build polynomial feature matrix  Phi  (N x (p+1))
p = 5
Phi = np.column_stack([x**k for k in range(p + 1)])

# OLS in feature space: same formula as before
alpha_hat = np.linalg.solve(Phi.T @ Phi, Phi.T @ y)

x_plot = np.linspace(-1, 1, 300)
Phi_plot = np.column_stack([x_plot**k for k in range(p + 1)])

fig, ax = plt.subplots()
ax.scatter(x, y, s=5, alpha=0.5, label="noisy data")
ax.plot(x_plot, f_true(x_plot), "C0--", label="true")
ax.plot(x_plot, Phi_plot @ alpha_hat, "C1-", label=f"degree-{p} fit")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
plt.show()

# %%

"""
## ARX models

With least-squares fresh in our minds, we now have everything we need to start fitting models to data!

The first auto-regressive model considered here is the auto-regressive with exogenous inputs (ARX) model. This is a linear formulation with,

$$
\Phi(H) = H \alpha
$$

where $\alpha$ is an unknown vector of linear weights that can be evaluated by the solution of the linear equation $\mathbf{y}= H\alpha$.

Because this is just a linear equation, we can fit it directly with OLS.

Lets look at an example using some data we simulated from a linear system.

First lets examine the data!

"""

# load in data generated for simple sdof
lin_data = np.load("../slides/arx_data.npz")

t_train = lin_data["t"]
y_train = lin_data["y"]
u_train = lin_data["u"].squeeze()

# plot the time series
# Plot of the data
fig = plt.figure()
axs = fig.subplots(2, 1, sharex=True)
axs[0].plot(t_train, u_train, c="C0")
axs[0].set_ylabel("u")
axs[1].plot(t_train, y_train, c="C1")
axs[1].set_ylabel("y")
axs[1].set_xlabel("t")
plt.show()


"""
A useful way to build intuition about how ARX models work is to plot the lagged outputs against each other.

For a linear system, the relationship between $y_{t-2}$, $y_{t-1}$ and $y_t$ must also be linear (indeed this is what we saw in the example above), so the data should lie on a flat plane in this three-dimensional lag space.

This is exactly the plane that the ARX model will learn.
"""

fig = plt.figure()
ax = fig.add_subplot(projection="3d")
sc = ax.scatter(y_train[:-2], y_train[1:-1], y_train[2:])
ax.set_xlabel("$y_{t-2}$")
ax.set_ylabel("$y_{t-1}$")
ax.set_zlabel("$y_{t}$")
plt.show()

# %%

"""
Next, lets build a Hankel matrix of our inputs and outputs.

We need to decide how many lagged inputs and outputs our model should have. More lags means a
more expressive model that can capture longer-range dynamics, but at the cost of more parameters
and a higher risk of overfitting.

We also need to be careful about the first few time steps: if a lag reaches further back than the
start of the data, we cannot form a complete row. The helper functions below return an offset
`slc` — the number of initial rows to skip — so that every row of $H$ is fully populated.
"""


def _hank(y, lags):
    n, d = y.shape[0], lags.max()
    return y[np.arange(d, n)[:, None] - lags[None]], d - n


def get_io_hankel(u, y, ulags, ylags):
    Hu, slcu = _hank(u, ulags)
    Hy, slcy = _hank(y, ylags)
    slc = max(slcy, slcu)
    H = np.hstack([Hu[slc:], Hy[slc:]])
    return H, slc


lags_u = np.arange(0, 2)  # e.g. [u_t, u_t-1]
lags_y = np.arange(1, 3)  # e.g. [y_t-1, y_t-2]
H, slc = get_io_hankel(u_train, y_train, lags_u, lags_y)
print(H.shape)  # n_data x n_features

"""
Now lets use the OLS formula to compute the least-squares parameters for the ARX model.
"""
# solve for the least-squares estimate of alpha
alpha = np.linalg.solve(H.T @ H, H.T @ y_train[slc:])

print(f"Least-squares prediction of  alpha: {alpha}")

# %%

"""
### One-step-ahead vs. multi-step-ahead prediction

the first step will be to evaluate the model in **one-step-ahead (OSA)** mode: at every time step we feed in the *true* lagged values of $y$ and $u$ and ask for a single prediction $\hat{y}_t$.

This is the easiest evaluation setting and gives an optimistic picture of model quality.

In practice, we often want to simulate the model autonomously into the future.

This is called **model predicted output (MPO)** or **free-running simulation**. 

Here, each predicted value $\hat{y}_t$ is fed back as the lagged input for the next step instead of the true $y_t$. Any error therefore accumulates over time, making MPO a much more demanding test of model quality.

The `MPO` function below implements this loop: it initialises the output buffer with the true initial conditions (enough to fill the longest lag window) and then unrolls the model forward in time, substituting its own predictions as the history.

Lets compare the predictions for OSA and MPO!

"""

# form our one step ahead predictions (single matmul - easy!)
yhat_OSA = H @ alpha


def MPO(Phi, u, y, lagsu, lagsy):
    t0 = np.maximum(np.max(lagsu), np.max(lagsy))
    hy = y[:t0]  # initial conditions for the MPO
    hu = u[:t0]
    yhat = np.zeros_like(y) * np.nan
    yhat[:t0] = hy  # copy initial conditions to output
    for t in range(t0, yhat.shape[0]):
        hu = u[t - t0 : t + 1][::-1]  # t->t-t0
        hy = yhat[t - t0 : t + 1][::-1]  # t->t-t0
        # note that in hy[0] is nan by construction
        yhat[t] = Phi(np.concat([hu[lagsu], hy[lagsy]]))
    return yhat


# this is the prediction equation at the core of our AR model!
def Phi(h):
    return h @ alpha


yhat_MPO = MPO(Phi, u_train, y_train, lags_u, lags_y)


def rmse(y, yhat):
    return np.sqrt(((y - yhat) ** 2).sum() / yhat.shape[0])


plt.figure()
plt.plot(t_train, y_train, c="C0", label="Truth")
plt.plot(
    t_train[slc:],
    yhat_OSA,
    "C1--",
    label=f"OSA rmse: {rmse(y_train[slc:], yhat_OSA):.4g}",
)
plt.plot(
    t_train,
    yhat_MPO,
    "C2--",
    label=f"MPO rmse: {rmse(y_train[slc:], yhat_MPO[slc:]):.4g}",
)
plt.legend()
plt.show()

"""
As we can see, the model performance is excellent in both cases, as we would expect for a linear model identifying linear dynamics with almost no noise.
"""

# %%
"""
## ARX on nonlinear data

As an interesting example, lets see how the linear ARX model fares on some nonlinear data.

For this, we will consider a simulated Duffing oscillator, a classic nonlinear system with a cubic restoring force,

$$
m\ddot{y} + c\dot{y} + ky + k_3 y^3 = u(t)
$$

The cubic term means the dynamics live on a curved surface in lag space, not a flat plane, so we expect a linear ARX model to struggle.
"""

duff_data = np.load("../slides/duffing_data.npz")

t_train = duff_data["t"]
u_train = duff_data["u"]
y_train = duff_data["y"][:, 0]  # two cols, y[:,0] is displ and y[:,1] is velocity


fig = plt.figure()
axs = fig.subplots(2, 1, sharex=True)
axs[0].plot(t_train, u_train, c="C0")
axs[0].set_ylabel("u")
axs[1].plot(t_train, y_train, c="C1")
axs[1].set_ylabel("y")
axs[1].set_xlabel("t")
plt.show()

lags_u = np.arange(0, 2)  # e.g. [u_t, u_t-1]
lags_y = np.arange(1, 3)  # e.g. [y_t-1, y_t-2]
H, slc = get_io_hankel(u_train, y_train, lags_u, lags_y)

alpha = np.linalg.solve(H.T @ H, H.T @ y_train[slc:])

yhat_OSA = H @ alpha


def Phi(h):
    return h @ alpha


yhat_MPO = MPO(Phi, u_train, y_train, lags_u, lags_y)

plt.figure()
plt.plot(t_train, y_train, c="C0", label="Truth")
plt.plot(
    t_train[slc:],
    yhat_OSA,
    "C1--",
    label=f"OSA rmse: {rmse(y_train[slc:], yhat_OSA):.4g}",
)
plt.plot(
    t_train,
    yhat_MPO,
    "C2--",
    label=f"MPO rmse: {rmse(y_train[slc:], yhat_MPO[slc:]):.4g}",
)
plt.legend()
plt.show()

"""
Zooming in makes the MPO divergence clear

Even where the OSA fit looks reasonable, the MPO drifts away because the linear model cannot represent the nonlinear restoring force.
"""

plt.figure()
plt.plot(t_train, y_train, c="C0", label="Truth")
plt.plot(
    t_train[slc:],
    yhat_OSA,
    "C1--",
    label=f"OSA rmse: {rmse(y_train[slc:], yhat_OSA):.4g}",
)
plt.plot(
    t_train,
    yhat_MPO,
    "C2--",
    label=f"MPO rmse: {rmse(y_train[slc:], yhat_MPO[slc:]):.4g}",
)
plt.legend()
plt.xlim([2.25, 3])
plt.show()

# %%

"""
As we can see, the performance of the ARX model in OSA is quite strong, even for this nonlinear system!

However, the MPO performance is poor — the linear model cannot capture the nonlinear restoring force of the Duffing oscillator, so errors grow quickly once it is simulating autonomously.

## Polynomial NARX

The natural extension is to replace the linear map $\Phi(H) = H\alpha$ with a **polynomial** one.

We apply a monomial feature map to each column of $H$ independently (no cross terms) and stack the results into an expanded feature matrix $\Psi$,

$$
\Psi = \begin{bmatrix} \mathbf{1} & H & H^{\circ 2} & \cdots & H^{\circ p} \end{bmatrix}
$$

where $H^{\circ k}$ denotes element-wise raising to the power $k$. The prediction model is then,

$$
\hat{y}_t = \Psi_t \alpha
$$

which is still **linear in $\alpha$**, so we can fit it with the same OLS formula as before.

Cross terms (e.g. $y_{t-1} \cdot u_t$) are possible but omitted here to keep the feature count manageable.

Lets see how the nonlinear model does on the nonlinear duffing equation data.
"""


def poly_features(H, degree):
    """Build polynomial feature matrix.
    Returns [1, H, H^2, ..., H^degree] column-wise,
    with no cross terms (e.g. no h1*h2).
    Shape: (N, 1 + d*degree) where d = H.shape[1].
    """
    return np.column_stack([np.ones(len(H))] + [H**k for k in range(1, degree + 1)])


degree = 3
phi = poly_features(H, degree)

alpha_pnarx = np.linalg.solve(phi.T @ phi, phi.T @ y_train[slc:])

yhat_OSA = phi @ alpha_pnarx


def Phi(h):
    return poly_features(h[None], degree).squeeze() @ alpha_pnarx


yhat_MPO = MPO(Phi, u_train, y_train, lags_u, lags_y)

plt.figure()
plt.plot(t_train, y_train, c="C0", label="Truth")
plt.plot(
    t_train[slc:],
    yhat_OSA,
    "C1--",
    label=f"OSA rmse: {rmse(y_train[slc:], yhat_OSA):.4g}",
)
plt.plot(
    t_train,
    yhat_MPO,
    "C2--",
    label=f"MPO rmse: {rmse(y_train[slc:], yhat_MPO[slc:]):.4g}",
)
plt.legend()
plt.show()

plt.figure()
plt.plot(t_train, y_train, c="C0", label="Truth")
plt.plot(
    t_train[slc:],
    yhat_OSA,
    "C1--",
    label=f"OSA rmse: {rmse(y_train[slc:], yhat_OSA):.4g}",
)
plt.plot(
    t_train,
    yhat_MPO,
    "C2--",
    label=f"MPO rmse: {rmse(y_train[slc:], yhat_MPO[slc:]):.4g}",
)
plt.legend()
plt.xlim([2.25, 3])
plt.show()

"""
As we can see, the fit is much improved compared to the linear model.
"""

"""
## FIR models

A special case worth knowing is the **Finite Impulse Response (FIR)** model, which drops the output feedback entirely and uses only lagged *inputs* in the hankel matrix.

$$
\hat{y}_t = \Phi(u_t, u_{t-1}, \ldots, u_{t-n_u+1})
$$

This corresponds to setting $n_y = 0$ in the NARX formulation, giving a Hankel matrix that contains only input columns.

Because there is no feedback of past predictions, FIR models are stable because prediction errors cannot feed back and grow. 

They are also trivial to fit with OLS using the methods used above.

The trade-off is that representing long-memory dynamics requires a large $n_u$, since all information about the system's past state must be encoded through the input history alone.

FIR models are therefore most useful for systems with a short, well-defined impulse response (e.g. lightly damped systems with fast dynamics), or as a simple baseline.
"""

"""
## Lag structure optimisation

One of the most practically important choices in any AR model is the **lag structure**: how many past outputs $n_y$ and inputs $n_u$ to include.

- Too few lags and the model cannot capture the memory of the system, predictions will be poor because not enough history is provided.
- Too many lags and the feature matrix grows, introducing more free parameters and increasing the risk of overfitting, particularly when data are limited.

A simple and effective strategy is **cross-validation**: fit the model for a range of lag values and pick the combination that minimises prediction error on a held-out validation set.

For a quick heuristic, the **AIC (Akaike Information Criterion)** penalises model complexity and can be computed cheaply from the OLS residuals,

$$
\mathrm{AIC} = N \log\!\left(\frac{\|\mathbf{y} - \hat{\mathbf{y}}\|^2}{N}\right) + 2d
$$

where $d$ is the number of features. Lower AIC is better. 

Because it penalises each additional parameter, it naturally trades off fit quality against model size.

In practice, selecting an optimal lag structure is not an easy task. 

For complex NARX models (like the ones we will see in the second half of this session), fitting the model many many times for each lag structure might be computationally prohibative.

This is particualrly painful when training the model requires optimisation for hyperparamers e.g. neural networks. 

When comparing performance on validation sets it can be hard to tell if performance changes are due to the lag structure or the hyperparamters. 

"""


"""
Now over to you!

See if you can fit a polynomial NARX model to one of the benchmark systems from the workshop (cascaded tanks).

Report your error on the test dataset - lets see who can get the best rmse score! 

(SOTA ~0.3 for black boxes on cascaded tanks)
More info: https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks
Published results: https://docs.google.com/spreadsheets/d/11qXEYX8NhD5URPkoXOv8x_8qXkcHzSuMJBs3Zf8pppQ/ 

Edit the example code below and see if you can improve the score.

Some hints / things to consider:
- effect of lag selection
- polynomial order
- data normalisation
- cross-validation to select hyperparameters / lags

"""

import nonlinear_benchmarks as nlb

train, test = nlb.Cascaded_Tanks()
t_train = np.arange(train.y.shape[0]) * train.sampling_time

# lags and hankel matrices
lags_u = np.arange(0, 2)  # e.g. [u_t, u_t-1, ...]
lags_y = np.arange(1, 3)  # e.g. [y_t-1, y_t-2, ...]
Htrain, slc = get_io_hankel(*train, lags_u, lags_y)

# polynomial basis
degree = 1
phi_train = poly_features(Htrain, degree)

# fit the model and define prediction equation
alpha_pnarx = np.linalg.solve(phi_train.T @ phi_train, phi_train.T @ train.y[slc:])


def Phi(h):
    return poly_features(h[None], degree).squeeze() @ alpha_pnarx


# compute the performance on the training data
yhat_train_OSA = phi_train @ alpha_pnarx
yhat_train_MPO = MPO(Phi, train.u, train.y, lags_u, lags_y)

plt.figure()
plt.plot(t_train, train.y, c="C0", label="Truth")
plt.plot(
    t_train[slc:],
    yhat_train_OSA,
    "C1--",
    label=f"OSA rmse: {rmse(train.y[slc:], yhat_train_OSA):.4g}",
)
plt.plot(
    t_train[slc:],
    yhat_train_MPO[slc:],
    "C2--",
    label=f"MPO rmse: {rmse(train.y[slc:], yhat_train_MPO[slc:]):.4g}",
)
plt.legend()
plt.title("Training set")
plt.show()


# compute the performance on the testing data
Htest, slc = get_io_hankel(*test, lags_u, lags_y)
t_test = np.arange(test.y.shape[0]) * test.sampling_time

yhat_test_OSA = poly_features(Htest, degree) @ alpha_pnarx
yhat_test_MPO = MPO(Phi, test.u, test.y, lags_u, lags_y)

plt.figure()
plt.plot(t_test, test.y, c="C0", label="Truth")
plt.plot(
    t_test[slc:],
    yhat_test_OSA,
    "C1--",
    label=f"OSA rmse: {rmse(test.y[slc:], yhat_test_OSA):.4g}",
)
plt.plot(
    t_test[slc:],
    yhat_test_MPO[slc:],
    "C2--",
    label=f"MPO rmse: {rmse(test.y[slc:], yhat_test_MPO[slc:]):.4g}",
)
plt.legend()
plt.title("Testing set")
plt.show()
