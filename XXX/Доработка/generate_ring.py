import gdspy

# --- 1. Создаём библиотеку и ячейку ---
lib = gdspy.GdsLibrary(unit=1e-6, precision=1e-9) # единицы: микрометры
cell = lib.new_cell('RING_RESONATOR')

# --- 2. Параметры (в микрометрах) ---
ring_radius = 10.0      # радиус кольца 10 мкм
ring_width = 0.5        # ширина волновода 500 нм
gap = 0.2               # зазор между кольцом и волноводом 200 нм
wg_width = 0.5          # ширина прямого волновода
wg_length = 30.0        # длина прямого волновода

# Слой 0: Фотоника (Si3N4)
LAYER_PHOTONICS = 0

# --- 3. Рисуем кольцо ---
# gdspy.Round создаёт кольцо из внутреннего и внешнего радиуса
ring = gdspy.Round(
    center=(0, 0),
    inner_radius=ring_radius - ring_width/2,
    radius=ring_radius + ring_width/2,
    layer=LAYER_PHOTONICS
)
cell.add(ring)

# --- 4. Рисуем прямой волновод (для связи) ---
# Он должен быть на расстоянии gap от кольца
# Верхняя граница волновода: ring_radius + ring_width/2 + gap
wg_y_center = ring_radius + ring_width/2 + gap + wg_width/2
waveguide = gdspy.Rectangle(
    (-wg_length/2, wg_y_center - wg_width/2),
    ( wg_length/2, wg_y_center + wg_width/2),
    layer=LAYER_PHOTONICS
)
cell.add(waveguide)

# --- 5. Сохраняем в бинарный GDSII ---
lib.write_gds('etvp_ring_demo.gds')
print("✅ Файл 'etvp_ring_demo.gds' создан. Открой его в KLayout, чтобы увидеть кольцо и волновод.")
