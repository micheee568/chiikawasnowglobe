from utils import *
from ray import *
from cli import render

# visual intersection test
tan = Material(vec([0.7, 0.5, 0.3]), k_s=0.3, p=60)
pink = Material(vec([0.8, 0.4, 0.5]), k_s=0.3, p=60)
gray = Material(vec([0.3, 0.3, 0.3]))

scene = Scene([
    CSG(Sphere(vec([-0.9, 0.7, 0.8]), 1.0, tan), Sphere(vec([-0.9, 0.7, -0.8]), 1.0, tan), "intersection"),
    CSG(Sphere(vec([0.9, 0.6, 0]), 0.6, pink), Plane(vec([0, 0, 0]), vec([0, 0, 1]), pink), "intersection"),
    Plane(vec([0, 0, 0]), vec([0, 1, 0]), gray),
])
lights = [PointLight(vec([6, 8, 8]), vec([200, 200, 200])), AmbientLight(0.15)]
camera = Camera(vec([3.5, 1.8, 3.5]), target=vec([0, 0.6, 0]), vfov=30, aspect=16/9)

render(camera, scene, lights)
