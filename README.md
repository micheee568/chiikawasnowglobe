# Chiikawa Snow Globe

A ray-traced snow globe, rendered with a ray tracer written in Python and NumPy.

![Final render of the snow globe](renders/final/snow_globe_final.png)

## The scene

Chiikawa, Hachiware, and Usagi sit inside a snowglobe, with 100 snowflakes floating around them. The globe has a gold rim, a dark wood base, and stands on a slightly reflective wooden table. There are three point lights that illuminate the scene: a warm key light from the front left, a cool rim light from behind on the right, and a small warm glow inside the globe.

The scene is defined in `snow_globe.py`, and the ray tracer is in `ray.py`.

## Features

- **Plane primitive:** an infinite plane defined by a point and a normal. It is used for the table, and as a half-space for cutting other shapes.
- **Constructive solid geometry (CSG):** union, intersection, and difference of solids, which can be nested. In the scene:
  - The globe is a hollow glass shell (one sphere minus another) with a flat bottom.
  - Usagi's ears are the lens-shaped intersection of two spheres.
  - The characters' bodies, base, gold collar, and snow mound are also cut with CSG.
- **Refraction:** transmissive materials bend light using Snell's law and handle total internal reflection.
- **Schlick Fresnel:** glass blends reflection and refraction by viewing angle, so it is more reflective at grazing angles.
- **Shadows through glass:** shadow rays ignore transmissive surfaces, so light reaches the inside of the globe.
- **Supersampling:** averages a grid of samples per pixel to smooth edges.
- **Parallel rendering:** splits the supersampling passes across multiple processes.

These build on the core ray tracer: sphere and triangle intersection, a perspective camera, Blinn-Phong shading, point and ambient lights, shadows, and recursive mirror reflection.