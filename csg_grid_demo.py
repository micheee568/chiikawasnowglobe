from utils import *
from ray import *
from cli import render

# left to right: union, intersection, difference, and a nested (A U B) - C.
tan = Material(vec([0.7, 0.5, 0.3]), k_s=0.3, p=60)
blue = Material(vec([0.3, 0.5, 0.8]), k_s=0.3, p=60)
pink = Material(vec([0.8, 0.4, 0.5]), k_s=0.3, p=60)
gray = Material(vec([0.3, 0.3, 0.3]))

def pair(c):
    return (Sphere(c + vec([-0.2, 0.5, 0]), 0.5, tan), Sphere(c + vec([0.25, 0.55, 0.15]), 0.45, blue))

def at(x):
    return vec([x, 0, 0])

scene = Scene([
    CSG(*pair(at(-2.4)), "union"),
    CSG(*pair(at(-0.8)), "intersection"),
    CSG(*pair(at(0.8)), "difference"),
    CSG(CSG(*pair(at(2.4)), "union"), Sphere(at(2.4) + vec([0, 0.5, 0.55]), 0.25, pink), "difference"),
    Plane(vec([0, 0, 0]), vec([0, 1, 0]), gray),
])
lights = [PointLight(vec([6, 8, 8]), vec([300, 300, 300])), AmbientLight(0.15)]
camera = Camera(vec([0, 2.0, 8.0]), target=vec([0, 0.5, 0]), vfov=25, aspect=16/9)

render(camera, scene, lights)
