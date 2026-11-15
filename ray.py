import numpy as np

from utils import *

"""
Core implementation of the ray tracer.  This module contains the classes (Sphere, Mesh, etc.)
that define the contents of scenes, as well as classes (Ray, Hit) and functions (shade) used in 
the rendering algorithm, and the main entry point `render_image`.

In the documentation of these classes, we indicate the expected types of arguments with a
colon, and use the convention that just writing a tuple means that the expected type is a
NumPy array of that shape.  Implementations can assume these types are preconditions that
are met, and if they fail for other type inputs it's an error of the caller.  (This might 
not be the best way to handle such validation in industrial-strength code but we are adopting
this rule to keep things simple and efficient.)
"""


class Ray:

    def __init__(self, origin, direction, start=0., end=np.inf):
        """Create a ray with the given origin and direction.

        Parameters:
          origin : (3,) -- the start point of the ray, a 3D point
          direction : (3,) -- the direction of the ray, a 3D vector (not necessarily normalized)
          start, end : float -- the minimum and maximum t values for intersections
        """
        # Convert these vectors to double to help ensure intersection
        # computations will be done in double precision
        self.origin = np.array(origin, np.float64)
        self.direction = np.array(direction, np.float64)
        self.start = start
        self.end = end


class Material:

    def __init__(self, k_d, k_s=0., p=20., k_m=0., k_a=None, ior=1.0, k_t=0.):
        """Create a new material with the given parameters.

        Parameters:
          k_d : (3,) -- the diffuse coefficient
          k_s : (3,) or float -- the specular coefficient
          p : float -- the specular exponent
          k_m : (3,) or float -- the mirror reflection coefficient
          k_a : (3,) -- the ambient coefficient (defaults to match diffuse color)
          ior : float -- index of refraction (1.0 = air, about 1.5 = glass)
          k_t : (3,) or float -- the transmitted (refracted) fraction; 0 means opaque
        """
        self.k_d = k_d
        self.k_s = k_s
        self.p = p
        self.k_m = k_m
        self.k_a = k_a if k_a is not None else k_d
        self.ior = ior
        self.k_t = k_t


class Hit:

    def __init__(self, t, point=None, normal=None, material=None, entering=None):
        """Create a Hit with the given data.

        Parameters:
          t : float -- the t value of the intersection along the ray
          point : (3,) -- the 3D point where the intersection happens
          normal : (3,) -- the 3D outward-facing unit normal to the surface at the hit point
          material : (Material) -- the material of the surface
          entering : bool -- for solids: True if the ray crosses into the solid here, False if it leaves
        """
        self.t = t
        self.point = point
        self.normal = normal
        self.material = material
        self.entering = entering

# Value to represent absence of an intersection
no_hit = Hit(np.inf)


class Sphere:

    def __init__(self, center, radius, material):
        """Create a sphere with the given center and radius.

        Parameters:
          center : (3,) -- a 3D point specifying the sphere's center
          radius : float -- a Python float specifying the sphere's radius
          material : Material -- the material of the surface
        """
        self.center = center
        self.radius = radius
        self.material = material

    def intersect(self, ray):
        """Computes the first (smallest t) intersection between a ray and this sphere.

        Parameters:
          ray : Ray -- the ray to intersect with the sphere
        Return:
          Hit -- the hit data
        """
        c = np.asarray(self.center, np.float64)
        d = ray.direction
        oc = ray.origin - c
        a = d @ d
        b = 2.0 * (d @ oc)
        cc = oc @ oc - float(self.radius) ** 2
        disc = b * b - 4.0 * a * cc
        if disc < 0:
            return no_hit
        sq = np.sqrt(disc)
        for t in ((-b - sq) / (2.0 * a), (-b + sq) / (2.0 * a)):
            if ray.start <= t <= ray.end:
                p = ray.origin + t * d
                n = (p - c) / float(self.radius)
                return Hit(t, p, n, self.material)
        return no_hit

    def intersect_all(self, ray):
        """All boundary crossings along the full line of the ray, sorted by t.

        Ignores ray.start and ray.end so that CSG can tell whether the ray origin is inside.
        Return:
          [Hit] -- empty on a miss or tangent, otherwise [entering hit, exiting hit]
        """
        c = np.asarray(self.center, np.float64)
        d = ray.direction
        oc = ray.origin - c
        a = d @ d
        b = 2.0 * (d @ oc)
        disc = b * b - 4.0 * a * (oc @ oc - float(self.radius) ** 2)
        if disc <= 0:
            return []
        sq = np.sqrt(disc)
        hits = []
        for t, entering in (((-b - sq) / (2.0 * a), True), ((-b + sq) / (2.0 * a), False)):
            p = ray.origin + t * d
            hits.append(Hit(t, p, (p - c) / float(self.radius), self.material, entering))
        return hits


class Plane:

    def __init__(self, point, normal, material):
        
        self.point = np.asarray(point, np.float64)
        self.normal = normalize(np.asarray(normal, np.float64))
        self.material = material

    def intersect(self, ray):
        
        denom = ray.direction @ self.normal
        if abs(denom) < 1e-12:
            return no_hit
        t = ((self.point - ray.origin) @ self.normal) / denom
        if t < ray.start or t > ray.end:
            return no_hit
        return Hit(t, ray.origin + t * ray.direction, self.normal, self.material)

    def intersect_all(self, ray):
        denom = ray.direction @ self.normal
        if abs(denom) < 1e-12:
            return []
        t = ((self.point - ray.origin) @ self.normal) / denom
        return [Hit(t, ray.origin + t * ray.direction, self.normal, self.material, denom < 0)]


class CSG:
    OPS = {"union": lambda in_a, in_b: in_a or in_b,
           "intersection": lambda in_a, in_b: in_a and in_b,
           "difference": lambda in_a, in_b: in_a and not in_b}
    
    FLIPS_B = {"difference"}

    def __init__(self, a, b, op):
        if op not in self.OPS:
            raise ValueError("unknown CSG op: %r" % (op,))
        self.a = a
        self.b = b
        self.op = op

    def intersect_all(self, ray):
        """Boundary crossings of the combined solid along the full line, sorted by t."""
        f = self.OPS[self.op]
        hits_a = self.a.intersect_all(ray)
        hits_b = self.b.intersect_all(ray)
        
        # a solid is inside at the start of the line exactly when its first crossing is an exit.
        state = [bool(hits_a) and not hits_a[0].entering, bool(hits_b) and not hits_b[0].entering]
        crossings = sorted([(h, 0) for h in hits_a] + [(h, 1) for h in hits_b], key=lambda c: c[0].t)
        inside = f(*state)
        out = []
        for h, owner in crossings:
            state[owner] = h.entering
            now = f(*state)
            if now != inside:
                n = -h.normal if owner == 1 and self.op in self.FLIPS_B else h.normal
                out.append(Hit(h.t, h.point, n, h.material, now))
                inside = now
        return out

    def intersect(self, ray):
        for h in self.intersect_all(ray):
            if ray.start <= h.t <= ray.end:
                return h
        return no_hit


class Triangle:

    def __init__(self, vs, material):
        """Create a triangle from the given vertices.

        Parameters:
          vs (3,3) -- an arry of 3 3D points that are the vertices (CCW order)
          material : Material -- the material of the surface
        """
        self.vs = vs
        self.material = material

    def intersect(self, ray):
        """Computes the intersection between a ray and this triangle, if it exists.

        Parameters:
          ray : Ray -- the ray to intersect with the triangle
        Return:
          Hit -- the hit data
        """
        vs = np.asarray(self.vs, np.float64)
        a, b, c = vs[0], vs[1], vs[2]
        e1 = b - a
        e2 = c - a
        d = ray.direction
        pvec = np.cross(d, e2)
        det = e1 @ pvec
        if abs(det) < 1e-12:
            return no_hit
        inv = 1.0 / det
        tvec = ray.origin - a
        beta = (tvec @ pvec) * inv
        if beta < 0 or beta > 1:
            return no_hit
        qvec = np.cross(tvec, e1)
        gamma = (d @ qvec) * inv
        if gamma < 0 or beta + gamma > 1:
            return no_hit
        t = (e2 @ qvec) * inv
        if t < ray.start or t > ray.end:
            return no_hit
        n = np.cross(e1, e2)
        n = n / np.linalg.norm(n)
        return Hit(t, ray.origin + t * d, n, self.material)


class Camera:

    def __init__(self, eye=vec([0,0,0]), target=vec([0,0,-1]), up=vec([0,1,0]), 
                 vfov=90.0, aspect=1.0):
        """Create a camera with given viewing parameters.

        Parameters:
          eye : (3,) -- the camera's location, aka viewpoint (a 3D point)
          target : (3,) -- where the camera is looking: a 3D point that appears centered in the view
          up : (3,) -- the camera's orientation: a 3D vector that appears straight up in the view
          vfov : float -- the full vertical field of view in degrees
          aspect : float -- the aspect ratio of the camera's view (ratio of width to height)
        """
        self.eye = eye
        self.aspect = aspect
        eye64 = np.asarray(eye, np.float64)
        w = normalize(eye64 - np.asarray(target, np.float64))
        u = normalize(np.cross(np.asarray(up, np.float64), w))
        v = np.cross(w, u)
        self.f = 1.0
        self.half_h = self.f * np.tan(np.radians(vfov) / 2.0)
        self.half_w = aspect * self.half_h
        self.M = np.eye(4)
        self.M[:3, 0] = u
        self.M[:3, 1] = v
        self.M[:3, 2] = w
        self.M[:3, 3] = eye64

    def generate_ray(self, img_point):
        """Compute the ray corresponding to a point in the image.

        Parameters:
          img_point : (2,) -- a 2D point in [0,1] x [0,1], where (0,0) is the upper left
                      corner of the image and (1,1) is the lower right.
        Return:
          Ray -- The ray corresponding to that image location (not necessarily normalized)
        """
        x = (2.0 * img_point[0] - 1.0) * self.half_w
        y = (1.0 - 2.0 * img_point[1]) * self.half_h
        d = self.M[:3, :3] @ np.array([x, y, -self.f])
        return Ray(self.M[:3, 3], d)


class PointLight:

    def __init__(self, position, intensity):
        """Create a point light at given position and with given intensity

        Parameters:
          position : (3,) -- 3D point giving the light source location in scene
          intensity : (3,) or float -- RGB or scalar intensity of the source
        """
        self.position = position
        self.intensity = intensity

    def illuminate(self, ray, hit, scene):
        """Compute the shading at a surface point due to this light.

        Parameters:
          ray : Ray -- the ray that hit the surface
          hit : Hit -- the hit data
          scene : Scene -- the scene, for shadow rays
        Return:
          (3,) -- the light reflected from the surface
        """
        p = hit.point
        n = hit.normal
        lvec = np.asarray(self.position, np.float64) - p
        r = np.linalg.norm(lvec)
        l = lvec / r
        
        sray = Ray(p, l, start=SHADOW_EPS, end=r)
        if scene.intersect(sray, shadow=True).t < np.inf:
            return vec([0, 0, 0])
        v = -ray.direction / np.linalg.norm(ray.direction)
        h = normalize(l + v)
        m = hit.material
        spec = max(0.0, n @ h) ** m.p
        diffuse = max(0.0, n @ l)
        return (m.k_d + m.k_s * spec) * self.intensity * diffuse / (r * r)


class AmbientLight:

    def __init__(self, intensity):
        """Create an ambient light of given intensity

        Parameters:
          intensity (3,) or float: the intensity of the ambient light
        """
        self.intensity = intensity

    def illuminate(self, ray, hit, scene):
        """Compute the shading at a surface point due to this light.

        Parameters:
          ray : Ray -- the ray that hit the surface
          hit : Hit -- the hit data
          scene : Scene -- the scene, for shadow rays
        Return:
          (3,) -- the light reflected from the surface
        """
        return hit.material.k_a * self.intensity


class Scene:

    def __init__(self, surfs, bg_color=vec([0.2,0.3,0.5])):
        """Create a scene containing the given objects.

        Parameters:
          surfs : [Sphere, Triangle] -- list of the surfaces in the scene
          bg_color : (3,) -- RGB color that is seen where no objects appear
        """
        self.surfs = surfs
        self.bg_color = bg_color

    def intersect(self, ray, shadow=False):
        """Computes the first (smallest t) intersection between a ray and the scene.

        Parameters:
          ray : Ray -- the ray to intersect with the scene
          shadow : bool -- if True, transmissive (glass) surfaces are ignored, so they don't block light
        Return:
          Hit -- the hit data
        """
        best = no_hit
        for s in self.surfs:
            h = s.intersect(ray)
            if shadow and h.t < np.inf and np.any(h.material.k_t):
                continue
            if h.t < best.t:
                best = h
        return best


MAX_DEPTH = 4
SHADOW_EPS = 1e-6

def refract(d, n, eta):
    cos_i = -d @ n
    k = 1 - eta**2 * (1 - cos_i**2)
    if k < 0:
        return None
    return eta * d + (eta * cos_i - np.sqrt(k)) * n

def schlick(cos, ior):
    r0 = ((1 - ior) / (1 + ior)) ** 2
    return r0 + (1 - r0) * (1 - cos) ** 5

def shade(ray, hit, scene, lights, depth=0):
    """Compute shading for a ray-surface intersection.

    Parameters:
      ray : Ray -- the ray that hit the surface
      hit : Hit -- the hit data
      scene : Scene -- the scene
      lights : [PointLight or AmbientLight] -- the lights
      depth : int -- the recursion depth so far
    Return:
      (3,) -- the color seen along this ray
    When mirror reflection is being computed, recursion will only proceed to a depth
    of MAX_DEPTH, with zero contribution beyond that depth.
    """
    color = np.zeros(3, np.float64)
    for light in lights:
        color = color + light.illuminate(ray, hit, scene)

    k_m = hit.material.k_m
    if depth < MAX_DEPTH and np.any(k_m):
        d = ray.direction / np.linalg.norm(ray.direction)
        n = hit.normal
        refl = d - 2.0 * (n @ d) * n
        rray = Ray(hit.point, refl, start=SHADOW_EPS)
        rhit = scene.intersect(rray)
        if rhit.t < np.inf:
            rcolor = shade(rray, rhit, scene, lights, depth + 1)
        else:
            rcolor = scene.bg_color
        color = color + k_m * rcolor

    k_t = hit.material.k_t
    if depth < MAX_DEPTH and np.any(k_t):
        d = ray.direction / np.linalg.norm(ray.direction)
        n = hit.normal
        entering = d @ n < 0
        if entering:                        # entering material
            eta = 1.0 / hit.material.ior
        else:                               # leaving material
            n = -n
            eta = hit.material.ior
        t_dir = refract(d, n, eta) # None if total internal reflection, so nothing transmited

        # fraction reflected: all of it on total internal reflection
        if t_dir is None:
            R = 1.0

        # Schilck using air side angle
        else:
            R = schlick(-d @ n if entering else -t_dir @ n, hit.material.ior)

        refl = d - 2.0 * (n @ d) * n
        rray = Ray(hit.point, refl, start=SHADOW_EPS)
        rhit = scene.intersect(rray)
        if rhit.t < np.inf:
            rcolor = shade(rray, rhit, scene, lights, depth + 1)
        else:
            rcolor = scene.bg_color
        color = color + R * rcolor

        if t_dir is not None:
            tray = Ray(hit.point, t_dir, start=SHADOW_EPS)
            thit = scene.intersect(tray)
            if thit.t < np.inf:
                tcolor = shade(tray, thit, scene, lights, depth + 1)
            else:
                tcolor = scene.bg_color
            color = color + (1 - R) * k_t * tcolor
    return color


def render_image(camera, scene, lights, nx, ny, offset=(0.5, 0.5)):
    """Render a ray traced image.

    Parameters:
      camera : Camera -- the camera defining the view
      scene : Scene -- the scene to be rendered
      lights : Lights -- the lights illuminating the scene
      nx, ny : int -- the dimensions of the rendered image
      offset : (2,) -- where in each pixel, in [0,1)^2, the single sample is taken
    Returns:
      (ny, nx, 3) float32 -- the RGB image
    """
    out = np.zeros((ny, nx, 3), np.float32)
    for i in range(ny):
        for j in range(nx):
            ray = camera.generate_ray(np.array([(j + offset[0]) / nx, (i + offset[1]) / ny]))
            hit = scene.intersect(ray)
            if hit.t < np.inf:
                out[i, j] = shade(ray, hit, scene, lights)
            else:
                out[i, j] = scene.bg_color
    return out
