import gdstk
import matplotlib.pyplot as plt

# --- 1. Создаём библиотеку и ячейку ---
lib = gdstk.Library(unit=1e-6, precision=1e-9) # единицы: микрометры
cell = lib.new_cell('RING_RESONATOR')

# --- 2. Параметры (в микрометрах) ---
ring_radius = 10.0      # радиус кольца 10 мкм
ring_width = 0.5        # ширина волновода 500 нм
gap = 0.2               # зазор 200 нм
wg_width = 0.5          # ширина прямого волновода
wg_length = 30.0        # длина прямого волновода

LAYER_PHOTONICS = 0

# --- 3. Рисуем кольцо (в gdstk это Ring) ---
ring = gdstk.Ring(
    center=(0, 0),
    inner_radius=ring_radius - ring_width/2,
    outer_radius=ring_radius + ring_width/2,
    layer=LAYER_PHOTONICS
)
cell.add(ring)

# --- 4. Рисуем прямой волновод ---
wg_y_center = ring_radius + ring_width/2 + gap + wg_width/2
waveguide = gdstk.Rectangle(
    (-wg_length/2, wg_y_center - wg_width/2),
    ( wg_length/2, wg_y_center + wg_width/2),
    layer=LAYER_PHOTONICS
)
cell.add(waveguide)

# --- 5. Сохраняем GDSII ---
lib.write_gds('etvp_ring_demo.gds')
print("✅ Файл 'etvp_ring_demo.gds' создан в /content/")

# --- 6. Визуализация в Colab ---
fig, ax = plt.subplots(figsize=(8, 6))
for polygon in cell.polygons:
    for points in polygon.points:
        ax.fill(points[:, 0], points[:, 1], alpha=0.5)
ax.set_aspect('equal')
ax.set_title('Кольцевой резонатор + волновод (вид сверху)')
ax.set_xlabel('X (мкм)')
ax.set_ylabel('Y (мкм)')
plt.grid(True, alpha=0.3)
plt.show()
