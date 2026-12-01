import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

# вихідні дані з умови (n = 8 груп родин)
x = np.array([1.2, 3.1, 5.3, 7.4, 9.6, 11.8, 14.5, 18.7], dtype=float)  # прибутки родини, тис. грн
y = np.array([0.9, 1.2, 1.8, 2.2, 2.6, 2.9, 3.3, 3.8], dtype=float)     # витрати на харчування, тис. грн
n = len(x)

# розрахунок параметрів парної лінійної регресії y = b0 + b1 * x (метод найменших квадратів)
x_mean = np.mean(x)
y_mean = np.mean(y)

b1 = np.sum((x - x_mean) * (y - y_mean)) / np.sum((x - x_mean) ** 2)
b0 = y_mean - b1 * x_mean

# теоретичні значення y_hat та залишки e
y_hat = b0 + b1 * x
residuals = y - y_hat

# оцінка тісноти зв'язку та якості моделі (критерій Фішера)
ss_tot = np.sum((y - y_mean) ** 2)       # загальна сума квадратів відхилень (TSS)
ss_reg = np.sum((y_hat - y_mean) ** 2)   # пояснена сума квадратів (ESS)
ss_res = np.sum(residuals ** 2)          # залишкова сума квадратів (RSS)

r_xy = np.corrcoef(x, y)[0, 1]           # лінійний коефіцієнт кореляції Пірсона
r_sq = ss_reg / ss_tot                   # коефіцієнт детермінації R^2

df1 = 1                                  # ступені свободи чисельника (k = 1 фактор)
df2 = n - 2                              # ступені свободи знаменника (n - k - 1 = 6)

ms_reg = ss_reg / df1                    # факторна дисперсія на 1 ступінь свободи
ms_res = ss_res / df2                    # залишкова дисперсія на 1 ступінь свободи

f_stat = ms_reg / ms_res                 # розрахункове значення критерію Фішера (F_розр)

try:
    from scipy.stats import f
    alpha = 0.05
    f_crit = f.ppf(1 - alpha, df1, df2)
    p_value = 1 - f.cdf(f_stat, df1, df2)
except ImportError:
    alpha = 0.05
    f_crit = 5.9874                      # табличне значення F(0.05; 1; 6)
    p_value = None

# виведення розрахункової таблиці та статистичних показників
df_table = pd.DataFrame({
    'Група': np.arange(1, n + 1),
    'x_i (Прибуток)': x,
    'y_i (Витрати)': y,
    'y_hat (Модель)': np.round(y_hat, 4),
    'Залишок e_i': np.round(residuals, 4)
})

print("=== ТАБЛИЦЯ ФАКТИЧНИХ ТА РОЗРАХУНКОВИХ ЗНАЧЕНЬ ===")
print(df_table.to_string(index=False))

print("\n=== ОСНОВНІ ПОКАЗНИКИ РЕГРЕСІЙНОГО АНАЛІЗУ ===")
print(f"Рівняння регресії: y = {b0:.4f} + {b1:.4f} * x")
print(f"Середній прибуток (x_сер): {x_mean:.4f} тис. грн")
print(f"Середні витрати (y_сер):   {y_mean:.4f} тис. грн")
print(f"Коефіцієнт кореляції (r):  {r_xy:.4f}")
print(f"Коефіцієнт детермінації (R^2): {r_sq:.4f} ({r_sq * 100:.2f}%)")
print(f"TSS = {ss_tot:.4f}, ESS = {ss_reg:.4f}, RSS = {ss_res:.4f}")

print("\n=== ОЦІНКА ЯКОСТІ ЗА КРИТЕРІЄМ ФІШЕРА (alpha = 0.05) ===")
print(f"Ступені свободи: df1 = {df1}, df2 = {df2}")
print(f"F_розр (розрахункове): {f_stat:.4f}")
print(f"F_табл (критичне):     {f_crit:.4f}")
if p_value is not None:
    print(f"p-value:               {p_value:.2e}")
print("Висновок за F-критерієм:",
      "F_розр > F_табл — рівняння регресії статистично значуще та адекватне."
      if f_stat > f_crit else "Рівняння регресії статистично незначуще.")

# побудова кореляційного поля та лінії регресії
plt.figure(figsize=(7, 5))
plt.scatter(x, y, color='royalblue', s=70, label='Фактичні дані (кореляційне поле)', zorder=3)

x_line = np.linspace(x.min() - 0.5, x.max() + 0.5, 100)
y_line = b0 + b1 * x_line
plt.plot(x_line, y_line, color='crimson', linewidth=2,
         label=f'Лінія регресії: y = {b0:.3f} + {b1:.3f}x\n$R^2 = {r_sq:.4f}$', zorder=2)

plt.title('Залежність витрат на продукти харчування (Y) від прибутку родини (X)')
plt.xlabel('Прибутки родини (X), тис. грн')
plt.ylabel('Витрати на продукти харчування (Y), тис. грн')
plt.grid(True, linestyle='--', alpha=0.6)
plt.legend()
plt.tight_layout()
plt.show()