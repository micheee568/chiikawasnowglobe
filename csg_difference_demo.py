from utils import *
from ray import *
from cli import render

# a sphere w/ a bite taken out by a second sphere 
tan = Material(vec([0.7, 0.5, 0.3]), k_s=0.3, p=60)
gray = Material(vec([0.3, 0.3, 0.3]))

scene = Scene([
    CSG(Sphere(vec([0, 0.7, 0]), 0.7, tan), Sphere(vec([0.3, 0.9, 0.5]), 0.45, tan), "difference"),
    Plane(vec([0, 0, 0]), vec([0, 1, 0]), gray),
])
lights = [PointLight(vec([6, 8, 8]), vec([200, 200, 200])), AmbientLight(0.15)]
camera = Camera(vec([2.5, 2.0, 4.0]), target=vec([0, 0.7, 0]), vfov=30, aspect=16/9)

render(camera, scene, lights)
