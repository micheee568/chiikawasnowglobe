from utils import *
from ray import *
from cli import render

# used for just visually testing the overlap 
tan = Material(vec([0.7, 0.5, 0.3]), k_s=0.3, p=60)
gray = Material(vec([0.3, 0.3, 0.3]))

scene = Scene([
    CSG(Sphere(vec([-0.3, 0.5, 0]), 0.5, tan), Sphere(vec([0.3, 0.5, 0]), 0.5, tan), "union"),
    Plane(vec([0, 0, 0]), vec([0, 1, 0]), gray),
])
lights = [PointLight(vec([6, 8, 8]), vec([200, 200, 200])), AmbientLight(0.15)]
camera = Camera(vec([0, 1.2, 4]), target=vec([0, 0.5, 0]), vfov=30, aspect=16/9)

render(camera, scene, lights)
