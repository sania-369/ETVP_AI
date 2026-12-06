import gdstk
import numpy as np
import matplotlib.pyplot as plt

# ============================================================
# 1. БИБЛИОТЕКА
# ============================================================
lib = gdstk.Library(unit=1e-6, precision=1e-9)

# ============================================================
# 2. ФОТОНИКА (Si₃N₄) — photonics.gds
# ============================================================
cell_phot = lib.new_cell('PHOTONICS')
PHI = (1 + 5**0.5) / 2
N_RINGS = 16
R_MIN, R_MAX = 10.0, 80.0
WG_WIDTH, GAP = 0.5, 0.2
LAYER_SI3N4 = 0

for i in range(N_RINGS):
    R = R_MIN * (PHI ** (i / 16.0))
    if R > R_MAX: break
    THETA = i * 0.05
    X = 500.0 + 15.0 * i * np.cos(THETA)
    Y = 500.0 + 15.0 * i * np.sin(THETA)
    ring = gdstk.ellipse((X, Y), radius=R + WG_WIDTH/2,
                         inner_radius=R - WG_WIDTH/2, layer=LAYER_SI3N4)
    cell_phot.add(ring)
    ANGLE = THETA + np.pi/2
    x1, y1 = X - 10.0 * np.cos(ANGLE), Y - 10.0 * np.sin(ANGLE)
    x2, y2 = X + 10.0 * np.cos(ANGLE), Y + 10.0 * np.sin(ANGLE)
    wg = gdstk.rectangle((x1 - WG_WIDTH/2, y1 - WG_WIDTH/2),
                         (x2 + WG_WIDTH/2, y2 + WG_WIDTH/2), layer=LAYER_SI3N4)
    cell_phot.add(wg)

# Порты (упрощённо)
cell_phot.add(gdstk.rectangle((0, 495), (50, 505), layer=LAYER_SI3N4))
cell_phot.add(gdstk.rectangle((950, 495), (1000, 505), layer=LAYER_SI3N4))

# ============================================================
# 3. JPA (Al) — jpa.gds
# ============================================================
cell_jpa = lib.new_cell('JPA')
LAYER_AL = 2
X_JPA, Y_JPA = 500.0, 500.0
cpw = gdstk.rectangle((X_JPA - 6, Y_JPA - 1.5),
                      (X_JPA + 6, Y_JPA + 1.5), layer=LAYER_AL)
cell_jpa.add(cpw)
junction = gdstk.rectangle((X_JPA + 5.5, Y_JPA - 0.15),
                           (X_JPA + 6.5, Y_JPA + 0.15), layer=LAYER_AL)
cell_jpa.add(junction)
pad1 = gdstk.rectangle((X_JPA - 20, Y_JPA - 50), (X_JPA + 20, Y_JPA - 40), layer=LAYER_AL)
pad2 = gdstk.rectangle((X_JPA - 20, Y_JPA + 40), (X_JPA + 20, Y_JPA + 50), layer=LAYER_AL)
cell_jpa.add(pad1)
cell_jpa.add(pad2)

# ============================================================
# 4. MEMS + СПИРАЛЬ (поли-Si) — mems.gds
# ============================================================
cell_mems = lib.new_cell('MEMS')
LAYER_POLY = 3
# Спираль 2 мм (влезает)
spiral = gdstk.FlexPath([(500, 500)], width=1.0, layer=LAYER_POLY, tolerance=0.01)
current_x, current_y = 500.0, 500.0
step = 5.0
direction = 0
for k in range(1, 50):
    if direction == 0: current_x += step
    elif direction == 1: current_y += step
    elif direction == 2: current_x -= step
    else: current_y -= step
    spiral.segment((current_x, current_y))
    direction = (direction + 1) % 4
    if k % 4 == 0: step += 5.0
cell_mems.add(spiral)
# MEMS-балка
beam = gdstk.rectangle((480, 500 - 1), (520, 500 + 1), layer=LAYER_POLY)
cell_mems.add(beam)
# Электрод
electrode = gdstk.rectangle((490, 490), (510, 495), layer=LAYER_POLY)
cell_mems.add(electrode)

# ============================================================
# 5. СОХРАНЕНИЕ
# ============================================================
lib.write_gds('photonics.gds')
lib.write_gds('jpa.gds')
lib.write_gds('mems.gds')
print("✅ Созданы три файла: photonics.gds, jpa.gds, mems.gds")

# ============================================================
# 6. ВИЗУАЛИЗАЦИЯ (исправленная)
# ============================================================
fig, axes = plt.subplots(1, 3, figsize=(18, 6))
cells = [cell_phot, cell_jpa, cell_mems]
titles = ['Фотоника (Si₃N₄)', 'JPA (Al)', 'MEMS (поли-Si)']

for ax, cell, title in zip(axes, cells, titles):
    for polygon in cell.polygons:
        points = polygon.points
        # gdstk может возвращать точки как плоский массив или как (N,2)
        if points.ndim == 2:
            x = points[:, 0]
            y = points[:, 1]
        else:
            x = points[0::2]
            y = points[1::2]
        # Проверка на совпадение длины
        if len(x) == len(y):
            ax.fill(x, y, alpha=0.5)
    ax.set_aspect('equal')
    ax.set_title(title)
    ax.set_xlim(0, 1000)
    ax.set_ylim(0, 1000)
    ax.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
