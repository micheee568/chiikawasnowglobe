from utils import *
from ray import *
from cli import render

# python chiikawa_blockout.py --nx 128 --outFile renders/preview.png 
cream = Material(vec([0.9, 0.85, 0.8]))
white = Material(vec([0.9, 0.9, 0.9]))
yellow = Material(vec([0.9, 0.8, 0.3]))
blue = Material(vec([0.3, 0.5, 0.8]))
pink = Material(vec([0.9, 0.5, 0.6]))
black = Material(vec([0.02, 0.02, 0.02]))
wood = Material(vec([0.35, 0.2, 0.1]))

def eyes(c, r=0.5):
    return [Sphere(c + vec([s * 0.17, 0.08, 0.46]), 0.04 * r / 0.5, black) for s in (-1, 1)]

def chiikawa(c):
    return [Sphere(c, 0.5, cream)] + eyes(c) + [
        Sphere(c + vec([s * 0.3, 0.45, 0]), 0.15, cream) for s in (-1, 1)] + [
        Sphere(c + vec([s * 0.28, -0.05, 0.4]), 0.06, pink) for s in (-1, 1)]

def hachiware(c):
    return [Sphere(c, 0.5, white)] + eyes(c) + [
        Sphere(c + vec([s * 0.28, 0.5, 0]), 0.14, blue) for s in (-1, 1)]

def usagi(c):
    ears = [Sphere(c + vec([s * 0.12, 0.5 + 0.15 * k, 0]), 0.1, yellow)
            for s in (-1, 1) for k in range(3)]
    return [Sphere(c, 0.5, yellow)] + eyes(c) + ears

scene = Scene(
    chiikawa(vec([-1.1, 0.5, 0])) + hachiware(vec([0, 0.5, 0])) + usagi(vec([1.1, 0.5, 0])) +
    [Plane(vec([0, 0, 0]), vec([0, 1, 0]), wood)])

lights = [
    PointLight(vec([6, 8, 8]), vec([200, 180, 150])),
    AmbientLight(0.15),
]

camera = Camera(vec([0, 1.5, 6]), target=vec([0, 0.6, 0]), vfov=30, aspect=16/9)

render(camera, scene, lights)
