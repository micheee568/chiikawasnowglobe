from utils import *
from ray import *
from cli import render

# python snow_globe.py --nx 128 --outFile renders/snow_globe/with_globe_v1.png
# Chiikawa, Hachiware and Usagi inside a glass snow globe on a wooden table

cream = Material(vec([0.9, 0.85, 0.8]))
white = Material(vec([0.9, 0.9, 0.9]))
yellow = Material(vec([0.9, 0.8, 0.3]))
blue = Material(vec([0.3, 0.5, 0.8]))
pink = Material(vec([0.9, 0.5, 0.6]))
black = Material(vec([0.02, 0.02, 0.02]))
wood = Material(vec([0.35, 0.2, 0.1]))
dark_wood = Material(vec([0.22, 0.12, 0.06]), k_s=0.1, p=30)
snow = Material(vec([0.95, 0.95, 0.95]))
glass = Material(vec([0, 0, 0]), k_s=0.4, p=200, ior=1.5, k_t=1.0) 

BASE_TOP = 0.25           # globe/characters are at this height
GLOBE = vec([0, 0.9, 0])  # center of the glass sphere
OUTER, INNER = 2.2, 2.1   # glass sphere radius


def floor_cut(material):
    return Plane(vec([0, BASE_TOP, 0]), vec([0, -1, 0]), material)

def squat(c, mat):
    return CSG(Sphere(c, 0.5, mat), floor_cut(mat), "intersection")

def eyes(c, r=0.5):
    return [Sphere(c + vec([s * 0.17, 0.08, 0.46]), 0.04 * r / 0.5, black) for s in (-1, 1)]

def chiikawa(c):
    return [squat(c, cream)] + eyes(c) + [
        Sphere(c + vec([s * 0.3, 0.45, 0]), 0.15, cream) for s in (-1, 1)] + [
        Sphere(c + vec([s * 0.28, -0.05, 0.4]), 0.06, pink) for s in (-1, 1)]

def hachiware(c):
    return [squat(c, white)] + eyes(c) + [
        Sphere(c + vec([s * 0.28, 0.5, 0]), 0.14, blue) for s in (-1, 1)]

def usagi(c):
    ears = [Sphere(c + vec([s * 0.12, 0.5 + 0.15 * k, 0]), 0.1, yellow)
            for s in (-1, 1) for k in range(3)]
    return [squat(c, yellow)] + eyes(c) + ears

centers = [vec([-1.1, 0.68, 0]), vec([0, 0.68, 0]), vec([1.1, 0.68, 0])]

# hollow glass sphere with flat bottom
shell = CSG(CSG(Sphere(GLOBE, OUTER, glass), Sphere(GLOBE, INNER, glass), "difference"),
            floor_cut(glass), "intersection")

# wooden table
slab = CSG(Plane(vec([0, BASE_TOP, 0]), vec([0, 1, 0]), dark_wood),
           Plane(vec([0, 0, 0]), vec([0, -1, 0]), dark_wood), "intersection")
base = CSG(Sphere(vec([0, BASE_TOP / 2, 0]), 2.3, dark_wood), slab, "intersection")

# snowflakes
rng = np.random.default_rng(4620)
flakes = []
while len(flakes) < 15:
    p = GLOBE + rng.uniform(-1.9, 1.9, 3)
    if np.linalg.norm(p - GLOBE) > 1.9 or p[1] < 0.4:
        continue
    if any(np.linalg.norm(p - c) < 0.85 for c in centers):
        continue
    flakes.append(Sphere(p, 0.04, snow))

scene = Scene(
    chiikawa(centers[0]) + hachiware(centers[1]) + usagi(centers[2]) + flakes +
    [shell, base, Plane(vec([0, 0, 0]), vec([0, 1, 0]), wood)],
    bg_color=vec([0.08, 0.1, 0.18]))

lights = [
    PointLight(vec([-5, 6, 6]), vec([250, 220, 180])),    # warm key, front left
    PointLight(vec([5, 5, -6]), vec([100, 130, 200])),    # cool rim, behind right
    AmbientLight(0.15),
]

camera = Camera(vec([0, 1.6, 9]), target=vec([0, 1.1, 0]), vfov=30, aspect=16/9)

render(camera, scene, lights)
