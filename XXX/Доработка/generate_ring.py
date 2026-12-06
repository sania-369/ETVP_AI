import gdstk
import matplotlib.pyplot as plt

lib = gdstk.Library(unit=1e-6, precision=1e-9)
cell = lib.new_cell('RING_RESONATOR')

ring_radius = 10.0
ring_width = 0.5
gap = 0.2
wg_width = 0.5
wg_length = 30.0
LAYER_PHOTONICS = 0

# Кольцо через ellipse
ring = gdstk.ellipse(
    (0, 0),
    ring_radius + ring_width/2,
    inner_radius=ring_radius - ring_width/2,
    layer=LAYER_PHOTONICS
)
cell.add(ring)

# Волновод
wg_y_center = ring_radius + ring_width/2 + gap + wg_width/2
waveguide = gdstk.rectangle(
    (-wg_length/2, wg_y_center - wg_width/2),
    ( wg_length/2, wg_y_center + wg_width/2),
    layer=LAYER_PHOTONICS
)
cell.add(waveguide)

lib.write_gds('etvp_ring_demo.gds')
print("✅ GDSII создан: etvp_ring_demo.gds")

# Визуализация
fig, ax = plt.subplots(figsize=(8, 6))
for polygon in cell.polygons:
    for points in polygon.points:
        ax.fill(points[:, 0], points[:, 1], alpha=0.5)
ax.set_aspect('equal')
ax.set_title('Кольцевой резонатор (gdstk)')
plt.grid(True, alpha=0.3)
plt.show()
