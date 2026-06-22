import numpy as np
from scipy.optimize import minimize


def solve_tikhonov_non_negative(A, c, alpha, order=0):
    """
    Решение Ab = c с регуляризацией Тихонова и ограничением b >= 0.
    """
    n = A.shape[1]

    # 1. Подготовка матрицы оператора производной L
    if order == 0:
        L = np.eye(n)
    elif order == 1:
        L = np.zeros((n - 1, n))
        for i in range(n - 1):
            L[i, i], L[i, i + 1] = -1, 1
    elif order == 2:
        L = np.zeros((n - 2, n))
        for i in range(n - 2):
            L[i, i], L[i, i + 1], L[i, i + 2] = 1, -2, 1
    else:
        raise ValueError("Order must be 0, 1, or 2")

    # 2. Определение функции потерь (Loss Function)
    # ||A*b - c||^2 + alpha^2 * ||L*b||^2
    def objective(b):
        residual = A @ b - c
        penalty = L @ b
        return np.sum(residual ** 2) + (alpha ** 2) * np.sum(penalty ** 2)

    # 3. Начальное приближение (пусть будет среднее значение по данным)
    b_start = np.ones(n) * (np.mean(c))

    # 4. Ограничение: каждый элемент b_i должен быть >= 0
    bounds = [(0, None) for _ in range(n)]

    # 5. Минимизация
    res = minimize(objective, b_start, method='L-BFGS-B', bounds=bounds)

    if not res.success:
        print("Внимание: оптимизация не сошлась!", res.message)

    return res.x

# --- Демонстрация ---
def test_tikhonov():
    # Создаем матрицу отклика (12x12)
    bins = 12
    A = np.zeros((bins, bins))
    for i in range(bins):
        for j in range(i, bins):
            A[i, j] = 1.0 / (j - i + 1)

    # Генерируем тестовый поток и данные
    b_true = np.zeros(bins)
    b_true[-1] = 100.0  # Только в последнем бине
    c_meas = A @ b_true + np.random.normal(0, 0.2, bins)

    # Сравниваем результаты
    alpha = 0.5
    b0 = solve_tikhonov_non_negative(A, c_meas, alpha, order=0)
    b1 = solve_tikhonov_non_negative(A, c_meas, alpha, order=1)
    b2 = solve_tikhonov_non_negative(A, c_meas, alpha, order=2)

    print(f"{'Bin':<5} | {'True':<7} | {'Order 0':<10} | {'Order 1':<10} | {'Order 2':<10}")
    print("-" * 55)
    for i in range(bins):
        print(f"{i:<5} | {b_true[i]:<7.1f} | {b0[i]:<10.2f} | {b1[i]:<10.2f} | {b2[i]:<10.2f}")


# Run the test
if __name__ == "__main__":
    test_tikhonov()