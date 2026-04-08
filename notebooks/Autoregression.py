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

This formulation allows one to express the prediction model as,

$$y_t = \Phi(H_t)$$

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


Note that this approach has a caveat that 
"""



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

We need to decide how many lagged inputs and outputs our model should have. More lags means a more expressive model that can capture longer-range dynamics, but at the cost of more parameters and a higher risk of overfitting.

We also need to be careful about the first few time steps: if a lag reaches further back than the start of the data, we cannot form a complete row. The helper functions below return an offset `slc` — the number of initial rows to skip — so that every row of $H$ is fully populated.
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

r"""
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


# %%


"""
Earlier we saw:
- AR models: motivation
- AR models and least-squares
    - least-squares recap!
    - ARX models 
    - Polynomial NARX models
    - FIR models
    - Lag selection
    - Tutorial session 1 + competition!

Now we will cover: 
- Advanced NARX models
    - Gaussian process NARX 
    - MLP NARX
    - Tutorial session 2 + competition!
"""


"""
# Advanced NARX models

Recall that for NARX models we have a prediciton equation in the form,

$$y_t = \Phi(H_t)$$

So far we have used linear (using OLS) and polynomials to represent the nonlinear static function $\Phi$. 

In this section we will consider two more 'advanced' approaches.

## Gaussian process NARX models

Another common choice for the nonlinearity in NARX models is to use a Gaussian process (GP) model. GPs offer flexible kernel regression and quantification of uncertainty with few hyperparameters.

The nonlinearity is therefore a probabilistic quantity given by,

$$
\Phi(H) \sim \mathcal{GP}\left(m(H),\, k(H, H')\right)
$$

The GP is entirely parametrised by the kernel function $K$ and the mean function $m$. In this study, GP NARX models are constructed with a squared-exponential kernel and zero-mean function.

Training GPs requires the specification of several kernel hyperparameters $\theta_K = \{\sigma_n^2, \sigma_f^2, \ell\}$.

By convention, these are optimised by minimisation of the negative-log marginal-likelihood (NLML) with respect to the training data.

For a zero-mean GP (the only type we will consider on this course), the NLML is given by,

$$
- \log p(\mathbf{y} \mid \theta_K) = \frac12 \mathbf{y}^T\Sigma^{-1}\mathbf{y} + \frac12 \log |\Sigma| + \frac{N}{2}\log 2\pi
$$

with $\Sigma = K(H, H) + \sigma^2_n I$, for the proposed noise variance term $\sigma_n^2$.

### Prediction

Once the hyperparameters are fixed, the GP gives a closed-form predictive distribution for a
new test point $H_*$,

$$
p(y_* \mid H_*, H, \mathbf{y}) = \mathcal{N}(\mu_*, \sigma^2_*)
$$

with predictive mean and variance,

$$
\mu_* = K(H_*, H)\,\Sigma^{-1}\mathbf{y}
$$

$$
\sigma^2_* = K(H_*, H_*) - K(H_*, H)\,\Sigma^{-1}\,K(H, H_*)
$$

This means the GP not only gives a point prediction but also a calibrated uncertainty estimate!

"""
from sklearn.gaussian_process import GaussianProcessRegressor
from sklearn.gaussian_process.kernels import RBF, WhiteKernel, ConstantKernel
from sklearn.preprocessing import StandardScaler, MinMaxScaler
from sklearn.gaussian_process.kernels import Matern, ExpSineSquared

#%%

"""
### Choice of kernel

The kernel (covariance function) is the core modelling choice in a GP — it encodes your prior beliefs about the structure of the unknown function before seeing any data.

Common kernels and what they express:

| Kernel | Prior belief |
|--------|-------------|
| Squared-exponential (SE / RBF) | Infinitely smooth, stationary |
| Matérn 5/2 | Twice differentiable, less smooth than SE |
| Matérn 3/2 | Once differentiable — good for physical signals with occasional sharp changes |
| Periodic | Strictly periodic with a fixed period |
| Linear (Dot product) | Linear functions through the origin |

Kernels can also be combined to represent more structured belief:
- sum: $k_1 + k_2$: function is a superposition of two independent components (e.g. smooth trend + periodic oscillation)
- product: $k_1 \times k_2$: one kernel modulates the other (e.g. locally periodic)

The code below shows five prior samples from each kernel so you can see the qualitative difference in function shape.
"""


X_k   = np.linspace(0, 2 * np.pi, 300)[:, None]

kernels = {
    "SE (RBF)":      RBF(length_scale=1.0),
    "Matérn 5/2":    Matern(length_scale=1.0, nu=2.5),
    "Matérn 3/2":    Matern(length_scale=1.0, nu=1.5),
    "Periodic":      ExpSineSquared(length_scale=1.0, periodicity=np.pi),
    "SE + Periodic": RBF(length_scale=2.0) + ExpSineSquared(length_scale=1.0, periodicity=np.pi),
}

fig, axes = plt.subplots(1, len(kernels), figsize=(14, 3), sharey=True)
for ax, (name, k) in zip(axes, kernels.items()):
    K = k(X_k) + 1e-9 * np.eye(len(X_k))
    for s in rng.multivariate_normal(np.zeros(len(X_k)), K, size=5):
        ax.plot(X_k, s, lw=1)
    ax.set_title(name, fontsize=9)
    ax.set_xlabel("$x$")
axes[0].set_ylabel("$f(x)$")
fig.suptitle("GP prior samples from different kernels")
plt.tight_layout()
plt.show()

"""
### Effect of Hyperparameters

Before fitting, lets build intuition for what the SE kernel hyperparameters control by drawing sample functions directly from the GP before it has seen any data.

The squared exponential kernel is:

$$
k(x, x') = \sigma_f^2 \exp\!\left(-\frac{(x-x')^2}{2\ell^2}\right)
$$

This kernel function has two hyperparameters:
- $\ell$ (length-scale): controls smoothness — small $\ell$ gives rapidly varying functions, large $\ell$ gives slowly varying ones.
- $\sigma_f$ (signal std): controls amplitude — scales how far functions deviate from the mean.
- $\sigma_n$ (noise std): observation noise — doesn't appear in the prior over functions, so it has no effect on the samples below. Its effect is visible in the fitting demo: a small $\sigma_n$ forces the posterior to interpolate the data closely, while a large $\sigma_n$ allows it to smooth through the observations.
"""

X_prior = np.linspace(0, 2 * np.pi, 200)[:, None]

# --- Vary length-scale (σ_f = 1 fixed) ---
fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
for ax, ll in zip(axes, [0.3, 1.0, 3.0]):
    K = RBF(length_scale=ll)(X_prior) + 1e-9 * np.eye(len(X_prior))
    for s in rng.multivariate_normal(np.zeros(len(X_prior)), K, size=5):
        ax.plot(X_prior, s, lw=1)
    ax.set_title(f"$\\ell = {ll}$")
    ax.set_xlabel("$x$")
axes[0].set_ylabel("$f(x)$")
fig.suptitle(r"GP prior samples — varying length-scale $\ell$  ($\sigma_f = 1$)")
plt.tight_layout()
plt.show()

# --- Vary signal std (ℓ = 1 fixed) ---
fig, axes = plt.subplots(1, 3, figsize=(11, 3), sharey=True)
for ax, sf in zip(axes, [0.3, 1.0, 3.0]):
    K = sf**2 * RBF(length_scale=1.0)(X_prior) + 1e-9 * np.eye(len(X_prior))
    for s in rng.multivariate_normal(np.zeros(len(X_prior)), K, size=5):
        ax.plot(X_prior, s, lw=1)
    ax.set_title(f"$\\sigma_f = {sf}$")
    ax.set_xlabel("$x$")
axes[0].set_ylabel("$f(x)$")
fig.suptitle(r"GP prior samples — varying signal std $\sigma_f$  ($\ell = 1$)")
plt.tight_layout()
plt.show()

#%%

"""
Now let's fit a GP to noisy observations and see how the optimised hyperparameters
adapt to the data.
"""

# Ground truth: noisy observations of sin(x)
f_true = lambda x: np.sin(x)
X_train = np.sort(rng.uniform(0, 2 * np.pi, 15))[:, None]
y_train = f_true(X_train).ravel() + 0.15 * rng.standard_normal(15)
X_plot  = np.linspace(-0.5, 2 * np.pi + 0.5, 300)[:, None]

# Deliberately poor initial hyperparameters to show what pre-optimisation looks like
kernel_init = ConstantKernel(constant_value=1.0) * RBF(length_scale=0.1) + WhiteKernel(noise_level=1.0)
gp_init = GaussianProcessRegressor(kernel=kernel_init, optimizer=None, normalize_y=True)
gp_init.fit(X_train, y_train)
mu_init, sigma_init = gp_init.predict(X_plot, return_std=True)

# After optimisation: sklearn minimises the negative log marginal likelihood over all hyperparameters
kernel = ConstantKernel() * RBF() + WhiteKernel()
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=10, normalize_y=True)
gp.fit(X_train, y_train)
print("Optimised kernel:", gp.kernel_)
mu, sigma = gp.predict(X_plot, return_std=True)

fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
for ax, m, s, title in zip(
    axes,
    [mu_init, mu],
    [sigma_init, sigma],
    [f"Before: $\\ell={kernel_init.k1.k2.length_scale}$, $\\sigma_n={kernel_init.k2.noise_level**0.5:.1f}$",
     f"After: $\\ell={gp.kernel_.k1.k2.length_scale:.2f}$, $\\sigma_n={gp.kernel_.k2.noise_level**0.5:.2f}$"],
):
    ax.plot(X_plot, f_true(X_plot), "k--", label="True function")
    ax.scatter(X_train, y_train, color="C0", zorder=5, label="Noisy observations", s=10)
    ax.plot(X_plot, m, color="C1", label="GP posterior mean")
    ax.fill_between(X_plot.ravel(), m - 2*s, m + 2*s, alpha=0.3, color="C1", label="±2 std")
    ax.set_title(title)
    ax.legend(fontsize=8)
plt.tight_layout()
plt.show()

#%%

"""
As we can see, we get a good estimate of the underlying function despite (very) sparse and noisy data!

Now that we have seen how a GP can be used in static regression - lets see how it can be used to fit a NARX model.

The setup will be much the same as before, we will build a Hankel matrix and then perform static GP regression from the rows of the Hankel to our observed dynamics and optimise our hyperparameters using the NLML.

First, lets look at the linear system.

Important Note: Always scale your inputs and outputs before fitting a GP NARX. The RBF kernel measures distances in feature space, so columns on different scales will completely swamp the kernel!

"""

import warnings
from sklearn.exceptions import ConvergenceWarning
warnings.filterwarnings("ignore", category=ConvergenceWarning)

lin_data = np.load("../slides/arx_data.npz")
t_arx = lin_data["t"]
y_arx = lin_data["y"]
u_arx = lin_data["u"].squeeze()

lags_u = np.arange(0, 2)   # [u(t), u(t-1)]
lags_y = np.arange(1, 3)   # [y(t-1), y(t-2)]
H_arx, slc_arx = get_io_hankel(u_arx, y_arx, lags_u, lags_y)

# Scale the Hankel matrix so every lag column has zero mean and unit variance
scaler = StandardScaler()
H_arx_s = scaler.fit_transform(H_arx)

kernel = ConstantKernel() * RBF() + WhiteKernel()
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=5, normalize_y=True)
gp.fit(H_arx_s, y_arx[slc_arx:])
print("Optimised kernel:", gp.kernel_)

yhat_OSA = gp.predict(H_arx_s)

def Phi_arx(h):
    return gp.predict(scaler.transform(h[None])).squeeze()

yhat_MPO = MPO(Phi_arx, u_arx, y_arx, lags_u, lags_y)

plt.figure()
plt.plot(t_arx, y_arx, c="C0", label="Truth")
plt.plot(t_arx[slc_arx:], yhat_OSA, "C1--",
         label=f"OSA  rmse={rmse(y_arx[slc_arx:], yhat_OSA):.4g}")
plt.plot(t_arx, yhat_MPO, "C2--",
         label=f"MPO  rmse={rmse(y_arx[slc_arx:], yhat_MPO[slc_arx:]):.4g}")
plt.legend()
plt.tight_layout()
plt.show()

"""
The GP NARX fits the linear system accurately in both OSA and MPO modes, confirming that the squared-exponential kernel has enough flexibility to recover the underlying linear dynamics.

Now let's try on the nonlinear Duffing oscillator.
"""

duff_data = np.load("../slides/duffing_data.npz")
t_duff = duff_data["t"]
u_duff = duff_data["u"]
y_duff = duff_data["y"][:, 0]   

lags_u = np.arange(0, 2)
lags_y = np.arange(1, 3)
H_duff, slc_duff = get_io_hankel(u_duff, y_duff, lags_u, lags_y)

scaler = StandardScaler()
H_duff_s = scaler.fit_transform(H_duff)

# Exact GP is O(n^3) — subsample randomly for tractability
train_idx = rng.choice(H_duff_s.shape[0], size=1000, replace=False)

kernel = ConstantKernel() * RBF() + WhiteKernel()
gp = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=0, normalize_y=True)
gp.fit(H_duff_s[train_idx], y_duff[slc_duff:][train_idx])
print("Optimised kernel:", gp.kernel_)

yhat_OSA = gp.predict(H_duff_s)

def Phi_duff(h):
    return gp.predict(scaler.transform(h[None])).squeeze()

yhat_MPO = MPO(Phi_duff, u_duff, y_duff, lags_u, lags_y)

plt.figure()
plt.plot(t_duff, y_duff, c="C0", label="Truth")
plt.plot(t_duff[slc_duff:], yhat_OSA, "C1--",
         label=f"OSA  rmse={rmse(y_duff[slc_duff:], yhat_OSA):.4g}")
plt.plot(t_duff, yhat_MPO, "C2--",
         label=f"MPO  rmse={rmse(y_duff[slc_duff:], yhat_MPO[slc_duff:]):.4g}")
# plt.xlim([2.0, 3.0])
plt.legend()
plt.tight_layout()
plt.show()

"""
For the duffing system, we see that the OSA performance is excellent even though we only saw ~1/3 of the data during training. In MPO we see good performance at fisrt that slowly deteriates as we simulate the system for longer. This is probably happening because we are not representing the edges of the cubic structure very well with the GP. When the GP is asked to make a prediction a long way from any training data, it returns to its prior (in this case zero). This is a problem for cubic-type nonlinearities because we end up 'softening' the edges of the nonlinearity (rather than growing cubicly). 

Although this might seem like a big problem, it can sometimes be convenient! In a control context we might not want our system to blow up away from training data and returning to a known prior might be prefereable! (stability proofs of GPNARX TBA!)

### Uncertainty propagation in MPO GPs

In OSA mode, the inputs to the GP are always the *true* lagged values, so the predictive variance $\sigma^2_*$ directly reflects observation noise and model uncertainty.

In MPO mode things are more complicated. 

Each prediction $\hat{y}_t$ is uncertain, and that uncertainty feeds into the next step's input. 

Exactly propagating this through the GP is intractable. Common practical approaches are:
- Moment matching: Approximating the distribution over inputs as Gaussian and propagate mean and variance analytically.
- Monte Carlo sampling: Draw many sample trajectories and average (simpler but expensive).
- Just ignore it! Feed the predictive mean forward, ignoring input uncertainty. This
  underestimates total uncertainty but is fast and often good enough in practice.

Here is a short example of MC sampling on the first 500 steps of the Duffing data:
"""


def Phi_duff_sample(h):
    mu, sigma = gp.predict(scaler.transform(h[None]), return_std=True)
    return rng.normal(mu, sigma).squeeze()

N_mc = 500
trajs   = np.array([MPO(Phi_duff_sample, u_duff[:N_mc], y_duff[:N_mc], lags_u, lags_y)
                    for _ in range(50)])
mc_mean = np.nanmean(trajs, axis=0)
mc_std  = np.nanstd(trajs,  axis=0)

fig, ax = plt.subplots(figsize=(10, 4))
for traj in trajs:
    ax.plot(t_duff[:N_mc], traj, color="C1", alpha=0.05, lw=0.5)
ax.plot(t_duff[:N_mc], mc_mean, "C1", lw=1.5, label="MC mean")
ax.fill_between(t_duff[:N_mc], mc_mean - 2*mc_std, mc_mean + 2*mc_std,
                alpha=0.3, color="C1", label="±2 std (MC)")
ax.plot(t_duff[:N_mc], y_duff[:N_mc], "C0", lw=1.5, label="Truth")
ax.legend()
ax.set_xlabel("$t$")
ax.set_ylabel("$y$")
ax.set_title("GP NARX MPO — Monte Carlo uncertainty propagation")
plt.tight_layout()
plt.show()

"""
In the above we see that the uncertainty quickly grows as we simulate forwards in time.

Note that the mean of the MC samples is not necessarily the same as the probpogated mean function weused before!

### Limitations of GP NARX

GPs have a lot of advantages but there are also some limitations to be aware of:
- Cubic scaling: Exact GP inference costs $\mathcal{O}(N^3)$ in training data size, which becomes prohibitive for more than ~1k datapoints. Sparse approximations exist but can be tricky.
- High-dimensional inputs: GPs struggle when the Hankel matrix has many columns (many lags), as the kernel becomes increasingly difficult to tune and the model loses discriminative power. Automatic relevence determination (ARD) can be applied to overcome this by applying a sperate lengthscale to each dimension of the Hankel matrix. 
"""


# %%
"""
## Neural-network NARX

### Neutral network revision

A neural network is just a (highly flexible) nonlinear function that can be used to perform regression. 

The major advantage of neural network type approaches is that they are differntiable with respect to their parameters, meaning that we can optimise the parameters by gradient desent.

there are many many approaches to building and training neural networks - today we will only consider a simple approach based on a MLP.

### MLP architecture

A multi-layer perceptron (MLP) is a feed-forward neural network built from $L$ layers of neurons. Given an input $\mathbf{x} \in \mathbb{R}^{d_0}$, the forward pass computes,

$$
\mathbf{h}^{(0)} = \mathbf{x}
$$

$$
\mathbf{h}^{(l)} = \sigma\!\left(W^{(l)}\,\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}\right), \qquad l = 1, \ldots, L-1
$$

$$
\hat{y} = W^{(L)}\,\mathbf{h}^{(L-1)} + b^{(L)}
$$

where $W^{(l)} \in \mathbb{R}^{d_l \times d_{l-1}}$ and $\mathbf{b}^{(l)} \in \mathbb{R}^{d_l}$ are learnable weights and biases, and $\sigma$ is an element-wise activation function (e.g. $\tanh$, ReLU). The final layer is typically linear (unbounded) for regression tasks.

For regression we minimise the mean squared error (MSE) loss over $N$ training examples,

$$
\mathcal{L}(\theta) = \frac{1}{N}\sum_{i=1}^{N}\bigl(y_i - \hat{y}_i(\theta)\bigr)^2
$$

where $\theta$ collects all weights and biases.

### Backpropagation (basics)

Because the network is a composition of differentiable functions, $\nabla_\theta \mathcal{L}$ can be evaluated exactly and efficiently by the chain rule, applied layer-by-layer in reverse. 

This is the idea behind backpropagation.

If we define the pre-activation at layer $l$ as $\mathbf{z}^{(l)} = W^{(l)}\mathbf{h}^{(l-1)} + \mathbf{b}^{(l)}$.

Starting from the output loss, the back-pass computes errors as $\boldsymbol{\delta}^{(l)} = \partial\mathcal{L}/\partial\mathbf{z}^{(l)}$ recursively:

$$
\boldsymbol{\delta}^{(L)} = \frac{\partial\mathcal{L}}{\partial\hat{y}}
$$

$$
\boldsymbol{\delta}^{(l)} = \Bigl({W^{(l+1)}}^{\!\top}\boldsymbol{\delta}^{(l+1)}\Bigr) \odot \sigma'\!\left(\mathbf{z}^{(l)}\right), \qquad l = L-1,\ldots,1
$$

from which the parameter gradients are,

$$
\frac{\partial\mathcal{L}}{\partial W^{(l)}} = \boldsymbol{\delta}^{(l)}\,{\mathbf{h}^{(l-1)}}^{\!\top}, \qquad \frac{\partial\mathcal{L}}{\partial \mathbf{b}^{(l)}} = \boldsymbol{\delta}^{(l)}
$$

These gradients are used by an optimiser (e.g. Adam or SGD) to update $\theta$ iteratively.

"""

from sklearn.neural_network import MLPRegressor

def f_true_mlp(x):
    return 1.0 - 4.0 * x - 2.0 * x**2 + 8.0 * x**3 + 3.0 * x**4 - 6.0 * x**5

sigma = 0.1
N = 2000
x = np.linspace(-1, 1, N)
y = f_true_mlp(x) + rng.normal(0, sigma, N)

mlp_static = MLPRegressor(
    hidden_layer_sizes=(8, 16, 8, 8),
    activation="tanh",
    max_iter=10_000,
    random_state=0,
)
mlp_static.fit(x[:, None], y)

x_plot = np.linspace(-1, 1, 300)
fig, ax = plt.subplots()
ax.scatter(x, y, s=5, alpha=0.5, label="noisy data")
ax.plot(x_plot, f_true_mlp(x_plot), "C0--", label="true")
ax.plot(x_plot, mlp_static.predict(x_plot[:, None]), "C1-", label="MLP fit")
ax.set_xlabel("x")
ax.set_ylabel("y")
ax.legend()
ax.set_title("MLP static regression")
plt.show()


# %%
"""
### MLP NARX models

The MLP replaces $\Phi$ in the NARX framework directly: we feed each row of the Hankel
matrix $H_t$ into the network and train to minimise the one-step-ahead MSE.

Because the prediction equation is just the network forward pass, we can plug it straight
into the `MPO` function used for all previous models.

As with GP NARX, it is important to scale the input features before fitting — the tanh
activation saturates for large inputs, and unscaled lag columns on different physical
scales will bias the internal distances.
"""

lin_data = np.load("../slides/arx_data.npz")
t_arx    = lin_data["t"]
y_arx    = lin_data["y"]
u_arx    = lin_data["u"].squeeze()

lags_u = np.arange(0, 5)
lags_y = np.arange(1, 5)
H_arx, slc_arx = get_io_hankel(u_arx, y_arx, lags_u, lags_y)

scaler_arx_x = MinMaxScaler()
H_arx_s      = scaler_arx_x.fit_transform(H_arx)

scaler_arx_y = MinMaxScaler()
y_arx_s      = scaler_arx_y.fit_transform(y_arx[slc_arx:, None]).ravel()

mlp_arx = MLPRegressor(
    hidden_layer_sizes=(8, 16, 8),
    activation="tanh",
    max_iter=1_000,
    tol=1e-10,
    early_stopping=True,
    validation_fraction=0.2,
    shuffle=False,
    random_state=0,
)
mlp_arx.fit(H_arx_s, y_arx_s)

yhat_OSA = scaler_arx_y.inverse_transform(
    mlp_arx.predict(H_arx_s)[:, None]
).ravel()


def Phi_mlp_arx(h):
    y_s = mlp_arx.predict(scaler_arx_x.transform(h[None]))
    return scaler_arx_y.inverse_transform(y_s[:, None]).squeeze()


yhat_MPO = MPO(Phi_mlp_arx, u_arx, y_arx, lags_u, lags_y)

plt.figure()
plt.plot(t_arx, y_arx, c="C0", label="Truth")
plt.plot(t_arx[slc_arx:], yhat_OSA, "C1--",
         label=f"OSA  rmse={rmse(y_arx[slc_arx:], yhat_OSA):.4g}")
plt.plot(t_arx, yhat_MPO, "C2--",
         label=f"MPO  rmse={rmse(y_arx[slc_arx:], yhat_MPO[slc_arx:]):.4g}")
plt.legend()
plt.title("MLP NARX — linear data")
plt.tight_layout()
plt.show()

# %%
duff_data = np.load("../slides/duffing_data.npz")
t_duff    = duff_data["t"]
u_duff    = duff_data["u"]
y_duff    = duff_data["y"][:, 0]

lags_u = np.arange(0, 2)
lags_y = np.arange(1, 3)
H_duff, slc_duff = get_io_hankel(u_duff, y_duff, lags_u, lags_y)

scaler_duff_x = MinMaxScaler()
H_duff_s      = scaler_duff_x.fit_transform(H_duff)

scaler_duff_y = MinMaxScaler()
y_duff_s      = scaler_duff_y.fit_transform(y_duff[slc_duff:, None]).ravel()

mlp_duff = MLPRegressor(
    hidden_layer_sizes=(8, 16, 8),
    activation="tanh",
    max_iter=1_000,
    tol=1e-10,
    early_stopping=True,
    validation_fraction=0.2,
    shuffle= False 
)
mlp_duff.fit(H_duff_s, y_duff_s)

yhat_OSA = scaler_duff_y.inverse_transform(
    mlp_duff.predict(H_duff_s)[:, None]
).ravel()

def Phi_mlp_duff(h):
    y_s = mlp_duff.predict(scaler_duff_x.transform(h[None]))
    return scaler_duff_y.inverse_transform(y_s[:, None]).squeeze()

yhat_MPO = MPO(Phi_mlp_duff, u_duff, y_duff, lags_u, lags_y)

plt.figure()
plt.plot(t_duff, y_duff, c="C0", label="Truth")
plt.plot(t_duff[slc_duff:], yhat_OSA, "C1--",
         label=f"OSA  rmse={rmse(y_duff[slc_duff:], yhat_OSA):.4g}")
plt.plot(t_duff, yhat_MPO, "C2--",
         label=f"MPO  rmse={rmse(y_duff[slc_duff:], yhat_MPO[slc_duff:]):.4g}")
plt.legend()
plt.title("MLP NARX — Duffing oscillator")
plt.tight_layout()
plt.show()

"""
### Results

On the **linear data**, both OSA and MPO performance are excellent: a small MLP has enough
capacity to learn a linear map, and because it sees all training data in one pass, errors
do not accumulate badly in MPO.

On the **Duffing oscillator**, OSA performance is strong — the network has seen the full
attractor during training so it can interpolate well one step at a time. MPO is the harder
test: without the true history to anchor each step, small errors feed back through the
lag terms. Whether MPO stays stable depends on how well the network has learned the cubic
restoring force across the whole input range, and on how aggressively the output is
scaled back to physical units.

### Limitations of MLP NARX

| Limitation | Detail |
|------------|--------|
| No closed-form solution | Parameters must be found by iterative gradient descent — training cost scales with dataset size and network depth |
| Hyperparameter sensitivity | Architecture (depth, width), learning rate, regularisation, and activation all affect the result; cross-validation is essential |
| No uncertainty quantification | Unlike GPs, a plain MLP returns a point prediction with no calibrated confidence interval |
| Extrapolation | Outside the training distribution, MLP outputs are arbitrary — there is no safe prior to return to (contrast with GP returning to zero mean) |
| Data hunger | MLPs typically need more data than polynomial or GP models to fit the same function accurately |

"""

# %%

"""

## Tutorial 2

Now over to you!

See if you can fit an MLP (or GP) NARX model to one of the benchmark systems from the
workshop (cascaded tanks).

Report your MPO error on the **test** dataset — lets see who can get the best RMSE score!

(SOTA ~0.3 for black boxes on cascaded tanks)
More info: https://www.nonlinearbenchmark.org/benchmarks/cascaded-tanks
Published results: https://docs.google.com/spreadsheets/d/11qXEYX8NhD5URPkoXOv8x_8qXkcHzSuMJBs3Zf8pppQ/

Edit the starter code below and see if you can improve the score.

Some things to consider:
- lag selection (try more lags)
- network architecture (width, depth, activation) for MLP NARX
- kernel choice for GP NARX (think about physics of system here)
- MinMaxScaler vs StandardScaler for inputs / outputs
- early stopping / regularisation to avoid overfitting
- comparing GP NARX vs MLP NARX on the same data

"""

import nonlinear_benchmarks as nlb

train, test = nlb.Cascaded_Tanks()
t_train = np.arange(train.y.shape[0]) * train.sampling_time
t_test  = np.arange(test.y.shape[0])  * test.sampling_time

# ── build Hankel matrices ────────────────────────────────────────────────────
lags_u = np.arange(0, 2)
lags_y = np.arange(1, 3)
Htrain, slc_train = get_io_hankel(*train, lags_u, lags_y)
Htest,  slc_test  = get_io_hankel(*test,  lags_u, lags_y)

# ── scale inputs and outputs ─────────────────────────────────────────────────
sx = MinMaxScaler()
Htrain_s = sx.fit_transform(Htrain)
Htest_s  = sx.transform(Htest)

sy = MinMaxScaler()
ytrain_s = sy.fit_transform(train.y[slc_train:, None]).ravel()

# ── fit MLP ──────────────────────────────────────────────────────────────────

reg = MLPRegressor(
    hidden_layer_sizes=(32, 32),
    activation="tanh",
    max_iter=2000,
    random_state=0,
)
reg.fit(Htrain_s, ytrain_s)

def Phi(h):
    y_s = reg.predict(sx.transform(h[None]))
    return sy.inverse_transform(y_s[:, None]).squeeze()

# ── or fit GP ──────────────────────────────────────────────────────────────────

# kernel = ConstantKernel() * RBF() + WhiteKernel()
# reg = GaussianProcessRegressor(kernel=kernel, n_restarts_optimizer=1, normalize_y=True)
# reg.fit(Htrain_s, ytrain_s[slc_train:])
# print("Optimised kernel:", gp.kernel_)

# yhat_OSA = gp.predict(Htrain_s)

# def Phi(h):
#     return sy.inverse_transform(reg.predict(sx.transform(h[None]))[None]).squeeze()


# ── training performance ──────────────────────────────────────────────────────
yhat_train_OSA = sy.inverse_transform(reg.predict(Htrain_s)[:, None]).ravel()
yhat_train_MPO = MPO(Phi, train.u, train.y, lags_u, lags_y)

plt.figure()
plt.plot(t_train, train.y, c="C0", label="Truth")
plt.plot(t_train[slc_train:], yhat_train_OSA, "C1--",
         label=f"OSA rmse: {rmse(train.y[slc_train:], yhat_train_OSA):.4g}")
plt.plot(t_train[slc_train:], yhat_train_MPO[slc_train:], "C2--",
         label=f"MPO rmse: {rmse(train.y[slc_train:], yhat_train_MPO[slc_train:]):.4g}")
plt.legend()
plt.title("Cascaded Tanks (train)")
plt.show()

# ── test performance ──────────────────────────────────────────────────────────
yhat_test_OSA = sy.inverse_transform(reg.predict(Htest_s)[:, None]).ravel()
yhat_test_MPO = MPO(Phi, test.u, test.y, lags_u, lags_y)

plt.figure()
plt.plot(t_test, test.y, c="C0", label="Truth")
plt.plot(t_test[slc_test:], yhat_test_OSA, "C1--",
         label=f"OSA rmse: {rmse(test.y[slc_test:], yhat_test_OSA):.4g}")
plt.plot(t_test[slc_test:], yhat_test_MPO[slc_test:], "C2--",
         label=f"MPO rmse: {rmse(test.y[slc_test:], yhat_test_MPO[slc_test:]):.4g}")
plt.legend()
plt.title("Cascaded Tanks (test)")
plt.show()

"""
# Closing summary

In this session we built up a complete picture of nonlinear autoregressive (NARX) models, from simple linear methods to Advanced nonlinear regressors:

| Model | $\Phi$ | Fit method | Uncertainty | Notes |
|-------|--------|-----------|-------------|-------|
| ARX | linear | OLS (closed form) | ✗ | Fast; fails on nonlinear dynamics |
| Polynomial NARX | polynomial basis | OLS (closed form) | ✗ | Interpretable; feature count grows fast |
| GP NARX | kernel regression | NLML optimisation | ✓ | Calibrated uncertainty; $\mathcal{O}(N^3)$ |
| MLP NARX | neural network | SGD / Adam | ✗ | Flexible; needs tuning; scales to large data |

Key takeaways:
- The NARX framing reduces dynamical system identification to static regression via the Hankel matrix.
- OSA performance is always more optimistic than MPO — always evaluate in free-running simulation.
- Scaling inputs (and outputs for MLP) is essential for kernel and neural-network methods.
- Lag selection matters for all methods; too few lags starves the model of history, too many introduces overfitting.
- GPs provide calibrated uncertainty at the cost of cubic scaling.
- MLPs scale to large datasets but are hyperparameter-sensitive.
"""

# %%
