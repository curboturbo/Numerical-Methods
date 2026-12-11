"""
Лабораторная 4.1, вариант 10.
Задача Коши: y'' + y' tg(x) + y cos^2(x) = 0, y(0)=0, y'(0)=1, x in [0,1], h=0.1
Методы: Эйлер, Рунге-Кутта 4-го порядка, Адамс 4-го порядка.
Оценка погрешности: метод Рунге-Ромберга и сравнение с точным решением.
"""
import math
import numpy as np

A, B = 0.0, 1.0
Y0, Z0 = 0.0, 1.0


def F(x, u):
    """Правая часть системы u = [y, z], z = y'."""
    y, z = u
    return np.array([z, -z * math.tan(x) - y * math.cos(x) ** 2])


def exact(x):
    # Решение при y(0)=0, y'(0)=1 (см. замечание в отчёте)
    return math.sin(math.sin(x))


def exact_given(x):
    # «Точное решение» из условия задания
    return math.cos(math.sin(x)) + math.sin(math.cos(x))


# ---------------------------------------------------------------- методы
def euler(h):
    n = round((B - A) / h)
    x = A + h * np.arange(n + 1)
    u = np.zeros((n + 1, 2))
    u[0] = [Y0, Z0]
    for k in range(n):
        u[k + 1] = u[k] + h * F(x[k], u[k])
    return x, u[:, 0]


def rk4_step(x, u, h):
    k1 = h * F(x, u)
    k2 = h * F(x + h / 2, u + k1 / 2)
    k3 = h * F(x + h / 2, u + k2 / 2)
    k4 = h * F(x + h, u + k3)
    return u + (k1 + 2 * k2 + 2 * k3 + k4) / 6


def rk4(h):
    n = round((B - A) / h)
    x = A + h * np.arange(n + 1)
    u = np.zeros((n + 1, 2))
    u[0] = [Y0, Z0]
    for k in range(n):
        u[k + 1] = rk4_step(x[k], u[k], h)
    return x, u[:, 0]


def adams4(h):
    """Явный метод Адамса 4-го порядка (4.25); первые 3 шага — РК4."""
    n = round((B - A) / h)
    x = A + h * np.arange(n + 1)
    u = np.zeros((n + 1, 2))
    u[0] = [Y0, Z0]
    for k in range(3):
        u[k + 1] = rk4_step(x[k], u[k], h)
    f = [F(x[k], u[k]) for k in range(4)]
    for k in range(3, n):
        u[k + 1] = u[k] + h / 24 * (55 * f[k] - 59 * f[k - 1] + 37 * f[k - 2] - 9 * f[k - 3])
        f.append(F(x[k + 1], u[k + 1]))
    return x, u[:, 0]


# ---------------------------------------------------------------- анализ
METHODS = {
    "Эйлер": (euler, 1),
    "Рунге-Кутта 4": (rk4, 4),
    "Адамс 4": (adams4, 4),
}


def runge_romberg(method, p, h):
    """Оценка погрешности решения с шагом h по решению с шагом h/2."""
    x, y_h = method(h)
    _, y_h2 = method(h / 2)
    y_h2_on_h = y_h2[::2]  # значения в узлах сетки с шагом h
    return x, y_h, (y_h2_on_h - y_h) / (2 ** p - 1)  # y_exact ~ y_h + R, R = (y_h2 - y_h)/(2^p-1)


def main(h=0.1):
    print(f"Проверка «точного решения» из условия: y(0) = {exact_given(0):.6f} (нужно 0)")
    print(f"Решение sin(sin x):                     y(0) = {exact(0):.6f}\n")

    for name, (method, p) in METHODS.items():
        x, y, R = runge_romberg(method, p, h)
        y_ex = np.array([exact(t) for t in x])
        err_exact = np.abs(y - y_ex)
        err_rr = np.abs(R)

        print(f"=== {name} (p = {p}), h = {h} ===")
        print(f"{'x':>5} {'y числ.':>13} {'y точн.':>13} {'|y-yт|':>11} {'Рунге-Ромберг':>14}")
        for k in range(len(x)):
            print(f"{x[k]:5.2f} {y[k]:13.8f} {y_ex[k]:13.8f} {err_exact[k]:11.3e} {err_rr[k]:14.3e}")
        print(f"max |y-yт| = {err_exact.max():.3e};  max Рунге-Ромберг = {err_rr.max():.3e}\n")

    # Эмпирический порядок точности по шагам h, h/2, h/4
    print("Эмпирический порядок точности (по максимальной ошибке):")
    for name, (method, p) in METHODS.items():
        errs = []
        for hh in (h, h / 2, h / 4):
            x, y = method(hh)
            errs.append(max(abs(y[k] - exact(x[k])) for k in range(len(x))))
        orders = [math.log2(errs[i] / errs[i + 1]) for i in range(2)]
        print(f"  {name:14s} ошибки: {errs[0]:.2e}, {errs[1]:.2e}, {errs[2]:.2e}; порядок ≈ {orders[0]:.2f}, {orders[1]:.2f}")

    # График
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
        xs = np.linspace(A, B, 200)
        fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
        ax[0].plot(xs, [exact(t) for t in xs], "k-", label="точное sin(sin x)")
        for name, (method, _) in METHODS.items():
            x, y = method(h)
            ax[0].plot(x, y, "o--", ms=4, label=name)
        ax[0].set_title(f"Решения, h = {h}"); ax[0].legend(); ax[0].grid(alpha=.3)
        for name, (method, _) in METHODS.items():
            x, y = method(h)
            ax[1].semilogy(x[1:], [abs(y[k] - exact(x[k])) + 1e-18 for k in range(1, len(x))], "o-", ms=4, label=name)
        ax[1].set_title("Абсолютная погрешность"); ax[1].legend(); ax[1].grid(alpha=.3)
        plt.tight_layout(); plt.savefig("lab_4_1_plot.png", dpi=120)
        print("\nГрафик сохранён: lab_4_1_plot.png")
    except ImportError:
        pass


if __name__ == "__main__":
    import sys
    main(float(sys.argv[1]) if len(sys.argv) > 1 else 0.1)
