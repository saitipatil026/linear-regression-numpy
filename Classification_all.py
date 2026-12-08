import copy
import matplotlib.pyplot as plt
import numpy as np


# --- 1. Base Functions (From Your Code) ---
def sigmoid(z):
    return 1 / (1 + np.exp(-z))


def compute_gradient_logistic(X, y, w, b):
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.0

    for i in range(m):
        f_wb_i = sigmoid(np.dot(X[i], w) + b)
        err_i = f_wb_i - y[i]
        for j in range(n):
            dj_dw[j] = dj_dw[j] + err_i * X[i, j]
        dj_db = dj_db + err_i
    dj_dw = dj_dw / m
    dj_db = dj_db / m

    return dj_db, dj_dw


# --- 2. Goal 1: Regularized Cost & Gradient Functions ---
def compute_cost_linear_reg(X, y, w, b, lambda_=1):
    m, n = X.shape
    cost = 0.0
    for i in range(m):
        f_wb_i = np.dot(X[i], w) + b
        cost += (f_wb_i - y[i]) ** 2
    cost = cost / (2 * m)

    reg_cost = sum(w[j] ** 2 for j in range(n))
    reg_cost = (lambda_ / (2 * m)) * reg_cost
    return cost + reg_cost


def compute_cost_logistic_reg(X, y, w, b, lambda_=1):
    m, n = X.shape
    cost = 0.0
    for i in range(m):
        z_i = np.dot(X[i], w) + b
        f_wb_i = sigmoid(z_i)
        cost += -y[i] * np.log(f_wb_i) - (1 - y[i]) * np.log(1 - f_wb_i)
    cost = cost / m

    reg_cost = sum(w[j] ** 2 for j in range(n))
    reg_cost = (lambda_ / (2 * m)) * reg_cost
    return cost + reg_cost


def compute_gradient_linear_reg(X, y, w, b, lambda_=1):
    m, n = X.shape
    dj_dw = np.zeros((n,))
    dj_db = 0.0

    for i in range(m):
        err = (np.dot(X[i], w) + b) - y[i]
        for j in range(n):
            dj_dw[j] += err * X[i, j]
        dj_db += err
    dj_dw = dj_dw / m
    dj_db = dj_db / m

    # Add regularization gradient
    for j in range(n):
        dj_dw[j] += (lambda_ / m) * w[j]

    return dj_db, dj_dw


def compute_gradient_logistic_reg(X, y, w, b, lambda_=1):
    m, n = X.shape
    # Reuse your unregularized function, then add the regularization term
    dj_db, dj_dw = compute_gradient_logistic(X, y, w, b)
    for j in range(n):
        dj_dw[j] += (lambda_ / m) * w[j]
    return dj_db, dj_dw


# --- 3. Regularized Gradient Descent ---
def gradient_descent_reg(X, y, w_in, b_in, alpha, num_iters, lambda_):
    w = copy.deepcopy(w_in)
    b = b_in
    for _ in range(num_iters):
        dj_db, dj_dw = compute_gradient_linear_reg(X, y, w, b, lambda_)
        w = w - alpha * dj_dw
        b = b - alpha * dj_db
    return w, b


# --- 4. Goal 2: Re-running an Overfitting Example with Regularization ---
# Create noisy sine-wave training data (m = 10 points)
np.random.seed(42)
x_train = np.linspace(0, 1, 10)
y_train = np.sin(2 * np.pi * x_train) + np.random.normal(0, 0.25, size=10)


# Create high-degree polynomial features (degree 8) to force overfitting
def map_poly_features(x, degree=8):
    return np.column_stack([x**d for d in range(1, degree + 1)])


X_poly = map_poly_features(x_train, degree=8)

# Train WITHOUT regularization (lambda = 0 -> overfits the noise)
w_init = np.zeros(X_poly.shape[1])
w_overfit, b_overfit = gradient_descent_reg(
    X_poly, y_train, w_init, 0.0, alpha=0.5, num_iters=15000, lambda_=0.0
)

# Train WITH regularization (lambda = 0.1 -> smooths the curve)
w_reg, b_reg = gradient_descent_reg(
    X_poly, y_train, w_init, 0.0, alpha=0.5, num_iters=15000, lambda_=0.1
)

# --- 5. Plot Comparison ---
x_plot = np.linspace(0, 1, 100)
X_plot_poly = map_poly_features(x_plot, degree=8)

fig, ax = plt.subplots(1, 2, figsize=(11, 4))

# Left plot: Overfitted model (lambda = 0)
ax[0].scatter(x_train, y_train, c="red", marker="x", s=70, label="Training Data")
ax[0].plot(
    x_plot,
    X_plot_poly @ w_overfit + b_overfit,
    c="blue",
    label="Fit ($\lambda = 0$)",
)
ax[0].set_title("Overfitting (No Regularization)")
ax[0].set_xlabel("x")
ax[0].set_ylabel("y")
ax[0].legend()

# Right plot: Regularized model (lambda = 0.1)
ax[1].scatter(x_train, y_train, c="red", marker="x", s=70, label="Training Data")
ax[1].plot(
    x_plot,
    X_plot_poly @ w_reg + b_reg,
    c="green",
    label="Fit ($\lambda = 0.1$)",
)
ax[1].set_title("Regularized Fit (Smooth Curve)")
ax[1].set_xlabel("x")
ax[1].set_ylabel("y")
ax[1].legend()

plt.tight_layout()
plt.show()
