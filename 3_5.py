"""
Лабораторная работа 3.5 (по теории п. 3.4)
Вычисление определённого интеграла F = ∫_{X0}^{Xk} y dx методами
прямоугольников, трапеций и Симпсона с шагами h1, h2 и оценка погрешности
методом Рунге-Ромберга-Ричардсона.

Вариант 9:  y = x / (x^2 + 9),  X0 = 0, Xk = 2, h1 = 0.5, h2 = 0.25
"""
import math


def f(x):
    return x / (x ** 2 + 9)


X0, XK = 0.0, 2.0
H1, H2 = 0.5, 0.25


# --------------------------------------------------------------------------
# Формулы с постоянным шагом
# --------------------------------------------------------------------------
def rectangles(f, a, b, h):
    """(3.23) Формула прямоугольников (средних), порядок p = 2."""
    n = round((b - a) / h)
    return h * sum(f(a + (i + 0.5) * h) for i in range(n))


def trapezoids(f, a, b, h):
    """(3.25) Формула трапеций, порядок p = 2."""
    n = round((b - a) / h)
    s = 0.5 * (f(a) + f(b)) + sum(f(a + i * h) for i in range(1, n))
    return h * s


def simpson(f, a, b, h):
    """(3.28) Формула Симпсона, порядок p = 4. Число интервалов должно быть чётным."""
    n = round((b - a) / h)
    if n % 2:
        raise ValueError("Для метода Симпсона число интервалов должно быть чётным")
    s = f(a) + f(b)
    s += 4 * sum(f(a + i * h) for i in range(1, n, 2))
    s += 2 * sum(f(a + i * h) for i in range(2, n, 2))
    return h * s / 3


def runge(F_h, F_kh, k, p):
    """(3.30) Уточнение по Рунге-Ромбергу-Ричардсону: F ≈ F_h + (F_h - F_kh)/(k^p - 1)."""
    return F_h + (F_h - F_kh) / (k ** p - 1)


METHODS = [
    ("прямоугольников", rectangles, 2),
    ("трапеций", trapezoids, 2),
    ("Симпсона", simpson, 4),
]


def print_table(h):
    """Таблица как в методичке: значения интеграла от X0 до x_i."""
    n = round((XK - X0) / h)
    print(f"Шаг h = {h}")
    print(f"{'i':>2} {'x_i':>7} {'y_i':>10} {'прямоуг.':>11} {'трапеций':>11} {'Симпсона':>11}")
    for i in range(n + 1):
        xi = X0 + i * h
        r = rectangles(f, X0, xi, h) if i else 0.0
        t = trapezoids(f, X0, xi, h) if i else 0.0
        s = f"{simpson(f, X0, xi, h):11.5f}" if i and i % 2 == 0 else f"{'':>11}" if i else f"{0.0:11.5f}"
        print(f"{i:>2} {xi:7.2f} {f(xi):10.5f} {r:11.5f} {t:11.5f} {s}")
    print()


def main():
    exact = 0.5 * math.log((XK ** 2 + 9) / (X0 ** 2 + 9))   # первообразная: 0.5*ln(x^2+9)
    k = H1 / H2

    print(f"y = x/(x^2+9), X0 = {X0}, Xk = {XK}, h1 = {H1}, h2 = {H2}")
    print(f"Точное значение F = 0.5*ln(13/9) = {exact:.5f}\n")

    print_table(H1)
    print_table(H2)

    print(f"{'Метод':<17}{'F(h1)':>10}{'F(h2)':>10}{'Рунге':>10}"
          f"{'погр.h1':>10}{'погр.h2':>10}{'погр.Рунге':>12}{'оценка R':>11}")
    print("-" * 90)
    for name, method, p in METHODS:
        F1 = method(f, X0, XK, H1)
        F2 = method(f, X0, XK, H2)
        Fr = runge(F2, F1, k, p)
        est = abs(F2 - F1) / (k ** p - 1)          # оценка погрешности F(h2) по Рунге
        print(f"{name:<17}{F1:10.5f}{F2:10.5f}{Fr:10.5f}"
              f"{abs(F1 - exact):10.5f}{abs(F2 - exact):10.5f}{abs(Fr - exact):12.5f}{est:11.5f}")

    # --- теоретические оценки остатка (3.24), (3.26), (3.29) для справки
    # M2 = max|f''|, M4 = max|f''''| на [X0, Xk] (поиск по мелкой сетке, производные
    # считаются конечными разностями)
    xs = [X0 + (XK - X0) * j / 2000 for j in range(2001)]
    d = 1e-3

    def d2(x):
        return (f(x + d) - 2 * f(x) + f(x - d)) / d ** 2

    d4_h = 0.02

    def d4(x):
        return (f(x - 2 * d4_h) - 4 * f(x - d4_h) + 6 * f(x) - 4 * f(x + d4_h) + f(x + 2 * d4_h)) / d4_h ** 4

    M2 = max(abs(d2(x)) for x in xs[1:-1])
    M4 = max(abs(d4(x)) for x in xs[2:-2])
    L = XK - X0
    print(f"\nМажорантные оценки остатка (M2 ≈ {M2:.4f}, M4 ≈ {M4:.4f}):")
    for h in (H1, H2):
        print(f"  h = {h}: прямоуг. ≤ {L * M2 * h**2 / 24:.5f}, "
              f"трапеций ≤ {L * M2 * h**2 / 12:.5f}, Симпсона ≤ {L * M4 * h**4 / 180:.6f}")


if __name__ == "__main__":
    main()
