"""
Лабораторная 4.2, вариант 10.
Краевая задача: x y'' - (2x+1) y' + (x+1) y = 0,  y'(1) = 3e,  y'(2) - 2 y(2) = 0,  x in [1, 2]
Точное решение: y = e^x x^2
Методы: стрельба (РК4 + метод секущих), конечно-разностный (прогонка).
Оценка погрешности: Рунге-Ромберг и сравнение с точным решением.
"""
import math
import sys
import numpy as np

A, B = 1.0, 2.0
DYA = 3 * math.e          # y'(1)
# правое условие: y'(2) - 2 y(2) = 0


def p(x): return -(2 * x + 1) / x
def q(x): return (x + 1) / x
def exact(x): return math.exp(x) * x ** 2


# ======================================================= метод стрельбы
def F(x, u):
    y, z = u
    return np.array([z, -p(x) * z - q(x) * y])


def rk4(eta, h):
    """Задача Коши y(1)=eta, y'(1)=3e. Возвращает x и y."""
    n = round((B - A) / h)
    x = A + h * np.arange(n + 1)
    u = np.zeros((n + 1, 2))
    u[0] = [eta, DYA]
    for k in range(n):
        k1 = h * F(x[k], u[k])
        k2 = h * F(x[k] + h / 2, u[k] + k1 / 2)
        k3 = h * F(x[k] + h / 2, u[k] + k2 / 2)
        k4 = h * F(x[k] + h, u[k] + k3)
        u[k + 1] = u[k] + (k1 + 2 * k2 + 2 * k3 + k4) / 6
    return x, u[:, 0], u[:, 1]


def Phi(eta, h):
    """Невязка правого граничного условия y'(2) - 2y(2)."""
    _, y, z = rk4(eta, h)
    return z[-1] - 2 * y[-1]


def shooting(h, eta0=1.0, eta1=2.0, eps=1e-10, verbose=False):
    f0, f1 = Phi(eta0, h), Phi(eta1, h)
    it = 0
    if verbose:
        print(f"{'j':>3} {'eta_j':>16} {'Phi(eta_j)':>16}")
        print(f"{0:3d} {eta0:16.10f} {f0:16.4e}\n{1:3d} {eta1:16.10f} {f1:16.4e}")
    while abs(f1) > eps and it < 50:
        eta2 = eta1 - (eta1 - eta0) / (f1 - f0) * f1   # метод секущих (4.34)
        eta0, f0 = eta1, f1
        eta1, f1 = eta2, Phi(eta2, h)
        it += 1
        if verbose:
            print(f"{it + 1:3d} {eta1:16.10f} {f1:16.4e}")
    x, y, _ = rk4(eta1, h)
    return x, y


# ================================================ конечно-разностный метод
def thomas(a, b, c, d):
    """Метод прогонки: a - ниж., b - главн., c - верх. диагонали."""
    n = len(d)
    alpha, beta = np.zeros(n), np.zeros(n)
    alpha[0], beta[0] = -c[0] / b[0], d[0] / b[0]
    for i in range(1, n):
        den = b[i] + a[i] * alpha[i - 1]
        alpha[i] = -c[i] / den if i < n - 1 else 0.0
        beta[i] = (d[i] - a[i] * beta[i - 1]) / den
    y = np.zeros(n)
    y[-1] = beta[-1]
    for i in range(n - 2, -1, -1):
        y[i] = alpha[i] * y[i + 1] + beta[i]
    return y


def fdm(h, order=2):
    """order=1: границы по (4.40), order=2: границы по (4.41) с исключением -> трёхдиагональная."""
    N = round((B - A) / h)
    x = A + h * np.arange(N + 1)
    a = np.zeros(N + 1); b = np.zeros(N + 1); c = np.zeros(N + 1); d = np.zeros(N + 1)
    # внутренние узлы: (1 - p h/2) y_{k-1} + (-2 + q h^2) y_k + (1 + p h/2) y_{k+1} = 0
    for k in range(1, N):
        a[k] = 1 - p(x[k]) * h / 2
        b[k] = -2 + q(x[k]) * h ** 2
        c[k] = 1 + p(x[k]) * h / 2
    if order == 1:
        # (y1 - y0)/h = 3e ;  (yN - y_{N-1})/h - 2 yN = 0
        b[0], c[0], d[0] = -1, 1, h * DYA
        a[N], b[N], d[N] = -1, 1 - 2 * h, 0
    else:
        # (-3y0 + 4y1 - y2)/(2h) = 3e, y2 исключаем из уравнения k=1
        b[0] = -3 + a[1] / c[1]
        c[0] = 4 + b[1] / c[1]
        d[0] = 2 * h * DYA
        # (3yN - 4y_{N-1} + y_{N-2})/(2h) - 2yN = 0, y_{N-2} исключаем из уравнения k=N-1
        a[N] = -4 - b[N - 1] / a[N - 1]
        b[N] = 3 - 4 * h - c[N - 1] / a[N - 1]
        d[N] = 0
    return x, thomas(a, b, c, d)


# ================================================================ анализ
METHODS = {
    "Стрельба (РК4)": (lambda h: shooting(h), 4),
    "КРМ, 1-й порядок на границах": (lambda h: fdm(h, 1), 1),
    "КРМ, 2-й порядок на границах": (lambda h: fdm(h, 2), 2),
}


def main(h=0.1):
    print(f"Шаг h = {h}\n\nИтерации метода стрельбы (шаг {h}):")
    shooting(h, verbose=True)
    print()
    for name, (m, pw) in METHODS.items():
        x, y = m(h)
        _, y2 = m(h / 2)
        R = (y2[::2] - y) / (2 ** pw - 1)          # оценка погрешности решения с шагом h/2
        yex = np.array([exact(t) for t in x])
        print(f"=== {name} (p = {pw}) ===")
        print(f"{'x':>5} {'y числ.':>13} {'y точн.':>13} {'|y-yт|':>11} {'Рунге-Ромберг':>14}")
        for k in range(len(x)):
            print(f"{x[k]:5.2f} {y[k]:13.8f} {yex[k]:13.8f} {abs(y[k]-yex[k]):11.3e} {abs(R[k]):14.3e}")
        print(f"max |y-yт| = {np.max(abs(y - yex)):.3e};  max Рунге-Ромберг = {np.max(abs(R)):.3e}\n")

    print("Эмпирический порядок точности (ошибки при h, h/2, h/4):")
    for name, (m, _) in METHODS.items():
        errs = []
        for hh in (h, h / 2, h / 4):
            x, y = m(hh)
            errs.append(max(abs(y[k] - exact(x[k])) for k in range(len(x))))
        print(f"  {name:30s} {errs[0]:.2e}, {errs[1]:.2e}, {errs[2]:.2e}; "
              f"порядок ≈ {math.log2(errs[0]/errs[1]):.2f}, {math.log2(errs[1]/errs[2]):.2f}")

    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = np.linspace(A, B, 200)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(xs, [exact(t) for t in xs], "k-", label="точное e^x x^2")
        for name, (m, _) in METHODS.items():
            x, y = m(h)
            ax[0].plot(x, y, "o--", ms=4, label=name)
        ax[0].set_title(f"Решения, h = {h}"); ax[0].legend(fontsize=8); ax[0].grid(alpha=.3)
        for name, (m, _) in METHODS.items():
            x, y = m(h)
            ax[1].semilogy(x, [abs(y[k] - exact(x[k])) + 1e-18 for k in range(len(x))], "o-", ms=4, label=name)
        ax[1].set_title("Абсолютная погрешность"); ax[1].legend(fontsize=8); ax[1].grid(alpha=.3)
        plt.tight_layout(); plt.savefig("lab_4_2_plot.png", dpi=120)
        print("\nГрафик сохранён: lab_4_2_plot.png")
    except ImportError:
        pass


if __name__ == "__main__":
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.1)
