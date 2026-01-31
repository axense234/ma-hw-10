import numpy as np
import matplotlib.pyplot as plt


def f(x, y, b):
    return 0.5 * (x ** 2 + b * y ** 2)


def grad_f(x, y, b):
    return np.array([x, b * y])


def exact_step(x, y, b):
    numerator = x ** 2 + b ** 2 * y ** 2
    denominator = x ** 2 + b ** 3 * y ** 2
    return numerator / denominator if denominator != 0 else 1.0


def gradient_descent(x0, y0, b, n_iter=30):
    x, y = x0, y0
    path = [(x, y)]
    for _ in range(n_iter):
        s = exact_step(x, y, b)
        g = grad_f(x, y, b)
        x -= s * g[0]
        y -= s * g[1]
        path.append((x, y))
    return np.array(path)


def start():
    # 1, 1/2, 1/5, 1/10
    b_vals = [1, 0.5, 0.2, 0.1]
    x0, y0 = 2.0, 2.0

    fig, axes = plt.subplots(2, 2, figsize=(10, 8))
    axes = axes.flatten()

    for idx, b in enumerate(b_vals):
        ax = axes[idx]
        path = gradient_descent(x0, y0, b, n_iter=30)

        # Contour plot
        X, Y = np.meshgrid(np.linspace(-2.5, 2.5, 400),
                           np.linspace(-2.5, 2.5, 400))
        Z = f(X, Y, b)
        levels = np.linspace(0, 2, 21)
        ax.contour(X, Y, Z, levels=levels, colors='gray', alpha=0.6, linewidths=0.5)

        # Path
        ax.plot(path[:, 0], path[:, 1], 'o-', markersize=3, linewidth=1.5, color='blue')
        ax.plot(0, 0, 'r*', markersize=10)
        ax.set_title(f'b = {b}')
        ax.set_xlabel('x')
        ax.set_ylabel('y')
        ax.set_aspect('equal')
        ax.set_xlim(-2.5, 2.5)
        ax.set_ylim(-2.5, 2.5)
        ax.grid(True, linestyle='--', alpha=0.5)

    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    start()