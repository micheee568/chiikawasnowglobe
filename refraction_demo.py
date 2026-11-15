from utils import *
from ray import *
from cli import render

# glass sphere in front of a checkerboard wall
dark = Material(vec([0.1, 0.1, 0.1]))
light = Material(vec([0.9, 0.9, 0.9]))
glass = Material(vec([0, 0, 0]), k_s=0.3, p=80, ior=1.5, k_t=1.0)

cols, rows, size, z = 20, 14, 0.5, -3.0
tris = []
for i in range(cols):
    for j in range(rows):
        x0, y0 = (i - cols / 2) * size, (j - rows / 2) * size
        m = dark if (i + j) % 2 == 0 else light
        a, b, c, d = [vec([x0, y0, z]), vec([x0 + size, y0, z]), vec([x0 + size, y0 + size, z]), vec([x0, y0 + size, z])]
        tris += [Triangle(np.array([a, b, c]), m), Triangle(np.array([a, c, d]), m)]

scene = Scene(tris + [Sphere(vec([0, 0, 0]), 1.0, glass)], bg_color=vec([0.5, 0.5, 0.5]))
lights = [PointLight(vec([4, 6, 6]), vec([150, 150, 150])), AmbientLight(0.4)]
camera = Camera(vec([0, 0, 5]), target=vec([0, 0, 0]), vfov=35, aspect=16/9)

render(camera, scene, lights)
