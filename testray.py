import unittest
import numpy as np
from ray import *
from utils import normalize, vec

def assert_direction_matches(v, w):
    np.testing.assert_almost_equal(normalize(v), normalize(w))


def flipy_vec(vect):
    v = vec(vect);
    v[1] = 1-v[1];
    return v;

class TestSphereIntersect(unittest.TestCase):

    def confirm_hit(self, sphere, ray):
        # make sure hit is self-consistent, then return it
        hit = sphere.intersect(ray)
        self.assertLess(hit.t, np.inf)
        np.testing.assert_almost_equal(ray.origin + hit.t * ray.direction, hit.point)
        np.testing.assert_almost_equal(normalize(hit.point - sphere.center), hit.normal)
        self.assertAlmostEqual(np.linalg.norm(hit.point - sphere.center), sphere.radius)
        self.assertIs(hit.material, sphere.material)
        return hit

    def test_unitsphere_hits(self):
        unit_sphere = Sphere(np.array([0,0,0]), 1.0, None)
        # dead center hit
        hit = self.confirm_hit(unit_sphere, Ray(vec([2.0,0.0,0.0]), vec([-1.0,0.0,0.0])))
        self.assertAlmostEqual(hit.t, 1.0)
        # dead center with non-unit direction
        hit = self.confirm_hit(unit_sphere, Ray(vec([3.0,0.0,0.0]), vec([-2.0,0.0,0.0])))
        self.assertAlmostEqual(hit.t, 1.0)
        # off center hit
        hit = self.confirm_hit(unit_sphere, Ray(vec([1.0,0.5,0.0]), vec([-1.0,0.0,0.0])))
        self.assertAlmostEqual(hit.t, 1 - np.sin(np.pi/3))
        # center hit from off axis
        hit = self.confirm_hit(unit_sphere, Ray(vec([2.0,3.0,4.0]), vec([-2.0,-3.0,-4.0])))
        self.assertAlmostEqual(hit.t, 1 - 1 / np.sqrt(29))

    def test_unitsphere_misses(self):
        unit_sphere = Sphere(vec([0,0,0]), 1.0, None)
        # on axis miss
        hit = unit_sphere.intersect(Ray(vec([2.0,3.0,0.0]), vec([-1.0,0.0,0.0])))
        self.assertEqual(hit.t, np.inf)

    def test_nonunit_hits(self):
        # all the same as the first case, but scaled by 3 and shifted by (-1, -5, -7)
        sphere = Sphere(vec([-1,-5,-7]), 3.0, None)
        hit = self.confirm_hit(sphere, Ray(vec([5.0,-5.0,-7.0]), vec([-3.0,0.0,0.0])))
        self.assertAlmostEqual(hit.t, 1.0)
        hit = self.confirm_hit(sphere, Ray(vec([8.0,-5.0,-7.0]), vec([-6.0,0.0,0.0])))
        self.assertAlmostEqual(hit.t, 1.0)
        hit = self.confirm_hit(sphere, Ray(vec([2.0,-3.5,-7.0]), vec([-3.0,0.0,0.0])))
        self.assertAlmostEqual(hit.t, 1 - np.sin(np.pi/3))


class TestCamera(unittest.TestCase):

    def test_default_camera(self):
        # A camera located at the origin facing the -z direction
        cam = Camera()
        # Center ray is straight down the axis
        ray = cam.generate_ray(flipy_vec([0.5, 0.5]))
        np.testing.assert_almost_equal(ray.origin, vec([0,0,0]))
        assert_direction_matches(ray.direction, vec([0,0,-1]))
        # FOV is 90 degrees, so corner rays are centered in octants
        ray = cam.generate_ray(flipy_vec([0, 0]))
        assert_direction_matches(ray.direction, vec([-1,-1,-1]))
        ray = cam.generate_ray(flipy_vec([1, 0]))
        assert_direction_matches(ray.direction, vec([ 1,-1,-1]))
        ray = cam.generate_ray(flipy_vec([0, 1]))
        assert_direction_matches(ray.direction, vec([-1, 1,-1]))

    def test_fov(self):
        # A camera with a different fov: rays should be scaled in x and y
        vfov = 60
        cam = Camera(vfov=vfov)
        s = np.tan(vfov/2 * np.pi/180)
        # Center ray is still straight down the axis
        ray = cam.generate_ray(flipy_vec([0.5, 0.5]))
        np.testing.assert_almost_equal(ray.origin, vec([0,0,0]))
        assert_direction_matches(ray.direction, vec([0,0,-1]))

    def test_aspect(self):
        # A camera with a different aspect ratio: rays should be scaled in x
        aspect = 1.5
        cam = Camera(aspect=aspect)
        # Center ray is still straight down the axis
        ray = cam.generate_ray(flipy_vec([0.5, 0.5]))
        np.testing.assert_almost_equal(ray.origin, vec([0,0,0]))
        assert_direction_matches(ray.direction, vec([0,0,-1]))

    def test_square_frame(self):
        # A camera with a frame where up is equal to v
        cam = Camera(eye=vec([1,2,2]), target=vec([1,4,2]), up=vec([0,0,1]))
        # Center ray is straight down the y axis
        ray = cam.generate_ray(flipy_vec([0.5, 0.5]))
        np.testing.assert_almost_equal(ray.origin, vec([1,2,2]))
        assert_direction_matches(ray.direction, vec([0,1,0]))
        # corners are like default camera but (x,y) is (x, z)
        ray = cam.generate_ray(flipy_vec([0, 0]))
        assert_direction_matches(ray.direction, vec([-1, 1,-1]))
        ray = cam.generate_ray(flipy_vec([1, 0]))
        assert_direction_matches(ray.direction, vec([ 1, 1,-1]))

    def test_arbitrary_frame(self):
        # A camera that lines up with nothing in particular
        eye = vec([3,4,5])
        target = vec([6,7,8])
        up = vec([1,2,3])
        vfov = 47
        cam = Camera(eye=eye, target=target, up=up, vfov=vfov)
        # Center ray points towards target
        ray = cam.generate_ray(flipy_vec([0.5, 0.5]))
        np.testing.assert_almost_equal(ray.origin, eye)
        assert_direction_matches(ray.direction, target - eye)


class TestPoinLight(unittest.TestCase):

    def shading_test(self, p, n, v, l, r, I, material, scene):
        # test with shading at p with normal n and view/illum directions v/l
        # r is distance to light, I is intensity
        t = 1.3        # arbitrary value
        d = -2.3 * v   # arbitrary scale
        ray = Ray(p - t*d, d)  # ray consistent with hit
        hit = Hit(t, p, n, material)
        light = PointLight(p + r * normalize(l), I)
        return light.illuminate(ray, hit, scene)

    def test_diffuse(self):
        # light directly overhead, unit distance and intensity
        np.testing.assert_allclose(
            self.shading_test(
                vec([0,0,0]), vec([0,1,0]), vec([1, 1, 0]),  # p, n, v
                vec([0,1,0]), 1, vec([1,1,1]),  # l, r, I
                Material(vec([0.2,0.4,0.6])), Scene([])
            ),
            vec([0.2,0.4,0.6])
        )
        # light at 60 degrees, unit distance and intensity
        np.testing.assert_allclose(
            self.shading_test(
                vec([0,0,0]), vec([0,1,0]), vec([1, 1, 0]),  # p, n, v
                vec([0,1,np.sqrt(3)]), 1, vec([1,1,1]),  # l, r, I
                Material(vec([0.2,0.4,0.6])), Scene([])
            ),
            0.5 * vec([0.2,0.4,0.6])
        )


class TestTriangleIntersect(unittest.TestCase):

    def test_simple(self):
        # A triangle on the xy plane and perpendicular rays
        tri = Triangle(np.array([[0,0,0], [1,0,0], [0,1,0]]), None)
        hit = tri.intersect(Ray(vec([0.3, 0.3, 1]), vec([0, 0, -1])))
        self.assertAlmostEqual(hit.t, 1.)
        np.testing.assert_allclose(hit.point, [0.3, 0.3, 0])
        np.testing.assert_allclose(hit.normal, [0, 0, 1])
        hit = tri.intersect(Ray(vec([-0.3, 0.3, 1]), vec([0, 0, -1])))
        self.assertEqual(hit.t, np.inf)

    def test_transformed(self):
        # The same triangle under a linear xf of positive determinant
        M = np.array([[3,1,4],[1,5,9],[2,6,5]])
        M = np.sign(np.linalg.det(M)) * M  # ensure no reflection
        u = np.array([2,7,1])
        tri = Triangle(np.array([u + M @ [0,0,0], u + M @ [1,0,0], u + M @ [0,1,0]]), None)
        hit = tri.intersect(Ray(u + M @ [0.3, 0.3, 1], M @ [0, 0, -1]))
        self.assertAlmostEqual(hit.t, 1.)
        np.testing.assert_allclose(hit.point, u + M @ [0.3, 0.3, 0])
        assert_direction_matches(hit.normal, np.linalg.inv(M.transpose()) @ [0, 0, 1])
        hit = tri.intersect(Ray(u + M @ [-0.3, 0.3, 1], M @ [0, 0, -1]))
        self.assertEqual(hit.t, np.inf)

class TestPlaneIntersect(unittest.TestCase):

    def setUp(self):
        self.plane = Plane(vec([0, 0, 0]), vec([0, 1, 0]), None)

    def test_hit_from_above(self):
        hit = self.plane.intersect(Ray(vec([0, 2, 0]), vec([0, -1, 0])))
        self.assertAlmostEqual(hit.t, 2.)
        np.testing.assert_allclose(hit.point, [0, 0, 0])
        np.testing.assert_allclose(hit.normal, [0, 1, 0])

    def test_parallel_misses(self):
        hit = self.plane.intersect(Ray(vec([0, 1, 0]), vec([1, 0, 0])))
        self.assertEqual(hit.t, np.inf)

    def test_behind_origin_misses(self):
        hit = self.plane.intersect(Ray(vec([0, 2, 0]), vec([0, 1, 0])))
        self.assertEqual(hit.t, np.inf)

    def test_normal_is_normalized(self):
        plane = Plane(vec([0, 0, 0]), vec([0, 3, 0]), None)
        hit = plane.intersect(Ray(vec([0, 2, 0]), vec([0, -1, 0])))
        np.testing.assert_allclose(hit.normal, [0, 1, 0])


class TestExtras(unittest.TestCase):

    def test_sphere_start_end(self):
        s = Sphere(vec([0, 0, 0]), 1.0, None)
        # origin inside: far hit
        self.assertAlmostEqual(s.intersect(Ray(vec([0, 0, 0]), vec([1, 0, 0]))).t, 1.0)
        # start past near hit: far hit
        self.assertAlmostEqual(s.intersect(Ray(vec([-3, 0, 0]), vec([1, 0, 0]), start=3.5)).t, 4.0)
        # end before hit: miss
        self.assertEqual(s.intersect(Ray(vec([-3, 0, 0]), vec([1, 0, 0]), end=1.5)).t, np.inf)
        # sphere behind ray: miss
        self.assertEqual(s.intersect(Ray(vec([3, 0, 0]), vec([1, 0, 0]))).t, np.inf)

    def test_triangle_start_end_parallel(self):
        tri = Triangle(np.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]]), None)
        self.assertEqual(tri.intersect(Ray(vec([0.3, 0.3, 1]), vec([0, 0, -1]), end=0.5)).t, np.inf)
        self.assertEqual(tri.intersect(Ray(vec([0.3, 0.3, 1]), vec([0, 0, -1]), start=1.5)).t, np.inf)
        self.assertEqual(tri.intersect(Ray(vec([0.3, 0.3, 1]), vec([1, 0, 0]))).t, np.inf)

    def test_scene_nearest(self):
        a = Sphere(vec([0, 0, 0]), 1.0, 'a')
        b = Sphere(vec([5, 0, 0]), 1.0, 'b')
        ray = Ray(vec([10, 0, 0]), vec([-1, 0, 0]))
        self.assertEqual(Scene([a, b]).intersect(ray).material, 'b')
        self.assertEqual(Scene([b, a]).intersect(ray).material, 'b')
        self.assertEqual(Scene([]).intersect(ray).t, np.inf)

    def light_setup(self, occluder_x):
        mat = Material(vec([0.5, 0.5, 0.5]))
        p, n = vec([0, 0, 0]), vec([0, 1, 0])
        ray = Ray(p + vec([-1, 1, 0]), vec([1, -1, 0]))
        hit = Hit(1.0, p, n, mat)
        light = PointLight(vec([0, 2, 0]), vec([1, 1, 1]))
        scene = Scene([Sphere(vec([0, occluder_x, 0]), 0.2, mat)])
        return light.illuminate(ray, hit, scene)

    def test_shadows(self):
        np.testing.assert_allclose(self.light_setup(1.0), 0)           # between
        self.assertGreater(self.light_setup(5.0)[0], 0)                # beyond light

    def test_ambient_and_specular(self):
        mat = Material(vec([0.2, 0.4, 0.6]), k_s=0.5, p=10)
        np.testing.assert_allclose(AmbientLight(0.3).illuminate(None, Hit(1, None, None, mat), None), 0.3 * vec([0.2, 0.4, 0.6]), rtol=1e-6)
        # v is the mirror of l about n: specular term fully on
        p, n = vec([0, 0, 0]), vec([0, 1, 0])
        ray = Ray(vec([-1, 1, 0]), vec([1, -1, 0]))
        light = PointLight(vec([1, 1, 0]) * np.sqrt(2) / 2, vec([1, 1, 1]))
        out = light.illuminate(ray, Hit(1, p, n, mat), Scene([]))
        r = 1.0
        np.testing.assert_allclose(out, (vec([0.2, 0.4, 0.6]) + 0.5) * np.sqrt(2) / 2, rtol=1e-5)

    def test_mirror_bg(self):
        mat = Material(vec([0, 0, 0]), k_m=0.5)
        scene = Scene([Sphere(vec([0, 0, 0]), 1.0, mat)], bg_color=vec([0.2, 0.4, 0.6]))
        ray = Ray(vec([0, 0, 5]), vec([0, 0, -1]))
        hit = scene.intersect(ray)
        np.testing.assert_allclose(shade(ray, hit, scene, []), 0.5 * vec([0.2, 0.4, 0.6]), rtol=1e-6)


class TestRenderOffset(unittest.TestCase):

    def test_offset_moves_sample(self):
        bg = vec([0.2, 0.4, 0.6])
        scene = Scene([Sphere(vec([0, 0, -5]), 1.0, Material(vec([1, 1, 1])))], bg_color=bg)
        cam = Camera(vfov=90)
        self.assertFalse(np.allclose(render_image(cam, scene, [AmbientLight(1)], 1, 1)[0, 0], bg))  # center hits sphere
        np.testing.assert_allclose(render_image(cam, scene, [AmbientLight(1)], 1, 1, (0.0, 0.0))[0, 0], bg)  # corner misses


class TestSphereIntersectAll(unittest.TestCase):

    def setUp(self):
        self.sphere = Sphere(vec([0, 0, 0]), 1.0, None)

    def test_through_ray(self):
        hits = self.sphere.intersect_all(Ray(vec([3, 0, 0]), vec([-1, 0, 0])))
        self.assertEqual([h.t for h in hits], [2.0, 4.0])
        self.assertEqual([h.entering for h in hits], [True, False])
        np.testing.assert_almost_equal(hits[0].normal, vec([1, 0, 0]))
        np.testing.assert_almost_equal(hits[1].normal, vec([-1, 0, 0]))  # outward at the far side

    def test_miss_and_tangent(self):
        self.assertEqual(self.sphere.intersect_all(Ray(vec([3, 2, 0]), vec([-1, 0, 0]))), [])
        self.assertEqual(self.sphere.intersect_all(Ray(vec([3, 1, 0]), vec([-1, 0, 0]))), [])

    def test_origin_inside_keeps_negative_t(self):
        hits = self.sphere.intersect_all(Ray(vec([0, 0, 0]), vec([1, 0, 0])))
        self.assertEqual([h.t for h in hits], [-1.0, 1.0])
        self.assertEqual([h.entering for h in hits], [True, False])


class TestPlaneIntersectAll(unittest.TestCase):

    def setUp(self):
        self.plane = Plane(vec([0, 1, 0]), vec([0, 1, 0]), None)  # solid is y < 1

    def test_into_and_out_of_back_side(self):
        down = self.plane.intersect_all(Ray(vec([0, 3, 0]), vec([0, -1, 0])))
        self.assertEqual([(h.t, h.entering) for h in down], [(2.0, True)])
        np.testing.assert_almost_equal(down[0].normal, vec([0, 1, 0]))
        up = self.plane.intersect_all(Ray(vec([0, 0, 0]), vec([0, 1, 0])))
        self.assertEqual([(h.t, h.entering) for h in up], [(1.0, False)])

    def test_parallel_and_behind(self):
        self.assertEqual(self.plane.intersect_all(Ray(vec([0, 3, 0]), vec([1, 0, 0]))), [])
        hits = self.plane.intersect_all(Ray(vec([0, 3, 0]), vec([0, 1, 0])))
        self.assertEqual([h.t for h in hits], [-2.0])  # behind the origin is kept for CSG


class TestCSGUnion(unittest.TestCase):

    def setUp(self):
        self.a = Sphere(vec([0, 0, 0]), 1.0, None)
        self.b = Sphere(vec([1, 0, 0]), 1.0, None)

    def test_overlap_keeps_outer_boundary_only(self):
        hits = CSG(self.a, self.b, "union").intersect_all(Ray(vec([-3, 0, 0]), vec([1, 0, 0])))
        self.assertEqual([(h.t, h.entering) for h in hits], [(2.0, True), (5.0, False)])
        np.testing.assert_almost_equal(hits[0].normal, vec([-1, 0, 0]))

    def test_disjoint_gives_four_hits(self):
        b = Sphere(vec([5, 0, 0]), 1.0, None)
        hits = CSG(self.a, b, "union").intersect_all(Ray(vec([-3, 0, 0]), vec([1, 0, 0])))
        self.assertEqual([h.t for h in hits], [2.0, 4.0, 7.0, 9.0])
        self.assertEqual([h.entering for h in hits], [True, False, True, False])

    def test_origin_inside_and_range(self):
        csg = CSG(self.a, self.b, "union")
        ray = Ray(vec([0.5, 0, 0]), vec([1, 0, 0]))  # inside both spheres
        self.assertAlmostEqual(csg.intersect(ray).t, 1.5)  # exit of b, not the exit of a at 0.5
        self.assertEqual(csg.intersect(Ray(vec([0.5, 0, 0]), vec([1, 0, 0]), end=1.0)).t, np.inf)

    def test_unknown_op(self):
        with self.assertRaises(ValueError):
            CSG(self.a, self.b, "xor")


class TestCSGIntersection(unittest.TestCase):

    def setUp(self):
        self.a = Sphere(vec([0, 0, 0]), 1.0, None)
        self.b = Sphere(vec([1, 0, 0]), 1.0, None)

    def test_overlap_gives_lens(self):
        hits = CSG(self.a, self.b, "intersection").intersect_all(Ray(vec([-3, 0, 0]), vec([1, 0, 0])))
        self.assertEqual([(h.t, h.entering) for h in hits], [(3.0, True), (4.0, False)])
        np.testing.assert_almost_equal(hits[0].normal, vec([-1, 0, 0]))  # b's surface bounds the lens on the left
        np.testing.assert_almost_equal(hits[1].normal, vec([1, 0, 0]))   # a's surface on the right

    def test_disjoint_gives_nothing(self):
        b = Sphere(vec([5, 0, 0]), 1.0, None)
        csg = CSG(self.a, b, "intersection")
        self.assertEqual(csg.intersect_all(Ray(vec([-3, 0, 0]), vec([1, 0, 0]))), [])
        self.assertEqual(csg.intersect(Ray(vec([-3, 0, 0]), vec([1, 0, 0]))).t, np.inf)

    def test_sphere_cut_by_half_space(self):
        plane = Plane(vec([0, 0, 0]), vec([0, 1, 0]), None)  # solid is y < 0
        hits = CSG(self.a, plane, "intersection").intersect_all(Ray(vec([0, 3, 0]), vec([0, -1, 0])))
        self.assertEqual([(h.t, h.entering) for h in hits], [(3.0, True), (4.0, False)])
        np.testing.assert_almost_equal(hits[0].normal, vec([0, 1, 0]))  # flat cut face


class TestCSGDifference(unittest.TestCase):

    def setUp(self):
        self.outer = Sphere(vec([0, 0, 0]), 1.0, None)
        self.inner = Sphere(vec([0, 0, 0]), 0.5, None)
        self.ray = Ray(vec([-3, 0, 0]), vec([1, 0, 0]))

    def test_hollow_shell_hits_and_flipped_normals(self):
        hits = CSG(self.outer, self.inner, "difference").intersect_all(self.ray)
        self.assertEqual([(h.t, h.entering) for h in hits], [(2.0, True), (2.5, False), (3.5, True), (4.0, False)])
        np.testing.assert_almost_equal(hits[0].normal, vec([-1, 0, 0]))  # outer surface, unchanged
        np.testing.assert_almost_equal(hits[1].normal, vec([1, 0, 0]))   # inner surface faces the hollow
        np.testing.assert_almost_equal(hits[2].normal, vec([-1, 0, 0]))
        np.testing.assert_almost_equal(hits[3].normal, vec([1, 0, 0]))

    def test_ray_into_hollow_sees_flipped_normal(self):
        hit = CSG(self.outer, self.inner, "difference").intersect(Ray(vec([-3, 0, 0]), vec([1, 0, 0]), start=2.2))
        self.assertAlmostEqual(hit.t, 2.5)
        np.testing.assert_almost_equal(hit.normal, vec([1, 0, 0]))

    def test_disjoint_subtrahend_changes_nothing(self):
        b = Sphere(vec([5, 0, 0]), 1.0, None)
        hits = CSG(self.outer, b, "difference").intersect_all(self.ray)
        self.assertEqual([h.t for h in hits], [2.0, 4.0])

    def test_order_matters(self):
        hits = CSG(self.inner, self.outer, "difference").intersect_all(self.ray)
        self.assertEqual(hits, [])  # the big sphere swallows the small one


class TestCSGNested(unittest.TestCase):

    def setUp(self):
        self.a = Sphere(vec([0, 0, 0]), 1.0, "a")
        self.b = Sphere(vec([1, 0, 0]), 1.0, "b")
        self.c = Sphere(vec([0.5, 0, 0]), 0.25, "c")
        self.ray = Ray(vec([-3, 0, 0]), vec([1, 0, 0]))

    def test_union_minus_sphere(self):
        hits = CSG(CSG(self.a, self.b, "union"), self.c, "difference").intersect_all(self.ray)
        self.assertEqual([h.entering for h in hits], [True, False, True, False])
        np.testing.assert_almost_equal([h.t for h in hits], [2.0, 3.25, 3.75, 5.0])
        self.assertEqual([h.material for h in hits], ["a", "c", "c", "b"])
        np.testing.assert_almost_equal(hits[1].normal, vec([1, 0, 0]))   # c's surface flipped toward the hollow
        np.testing.assert_almost_equal(hits[2].normal, vec([-1, 0, 0]))

    def test_nested_as_subtrahend(self):
        hits = CSG(self.a, CSG(self.b, self.c, "intersection"), "difference").intersect_all(self.ray)
        np.testing.assert_almost_equal([h.t for h in hits], [2.0, 3.25, 3.75, 4.0])
        np.testing.assert_almost_equal(hits[1].normal, vec([1, 0, 0]))

    def test_scene_uses_csg_as_surface(self):
        scene = Scene([CSG(CSG(self.a, self.b, "union"), self.c, "difference")])
        hit = scene.intersect(self.ray)
        self.assertAlmostEqual(hit.t, 2.0)
        self.assertEqual(hit.material, "a")
        self.assertAlmostEqual(scene.intersect(Ray(vec([-3, 0, 0]), vec([1, 0, 0]), start=2.5)).t, 3.25)


class TestRefract(unittest.TestCase):

    def setUp(self):
        self.n = vec([0, 1, 0])

    def test_material_defaults(self):
        m = Material(vec([1, 1, 1]))
        self.assertEqual(m.ior, 1.0)
        self.assertEqual(m.k_t, 0.)

    def test_normal_incidence_goes_straight(self):
        np.testing.assert_almost_equal(refract(vec([0, -1, 0]), self.n, 1 / 1.5), vec([0, -1, 0]))

    def test_eta_one_unchanged(self):
        d = normalize(vec([1, -1, 0]))
        np.testing.assert_almost_equal(refract(d, self.n, 1.0), d)

    def test_snell_45_degrees_into_glass(self):
        d = normalize(vec([1, -1, 0]))
        t = refract(d, self.n, 1 / 1.5)
        np.testing.assert_almost_equal(t, vec([np.sqrt(2) / 3, -np.sqrt(7) / 3, 0]))
        self.assertAlmostEqual(t[0], np.sin(np.pi / 4) / 1.5)   # sin(theta_t) = sin(theta_i) / 1.5

    def test_total_internal_reflection(self):
        d = normalize(vec([1, -0.1, 0]))
        self.assertIsNone(refract(d, self.n, 1.5))


class TestTransmission(unittest.TestCase):

    def setUp(self):
        self.bg = vec([0.2, 0.4, 0.6])
        self.glass = Material(vec([0, 0, 0]), ior=1.5, k_t=0.5)
        self.sphere = Sphere(vec([0, 0, 0]), 1.0, self.glass)
        self.scene = Scene([self.sphere], bg_color=self.bg)

    def test_ray_through_center_of_glass_sphere(self):
        ray = Ray(vec([0, 0, 5]), vec([0, 0, -1]))
        hit = self.scene.intersect(ray)
        R, T = 0.04, 0.96 * 0.5
        f = 0.0                       
        f = T                        
        f = R * f + T                   
        f = R * f + T                 
        f = R * 1.0 + T * f            
        np.testing.assert_allclose(shade(ray, hit, self.scene, []), f * self.bg, rtol=1e-6)

    def test_off_center_ray_bends_toward_axis(self):
        ray = Ray(vec([0.5, 0, 5]), vec([0, 0, -1]))
        hit = self.scene.intersect(ray)
        t_dir = refract(vec([0, 0, -1]), hit.normal, 1 / 1.5)
        self.assertLess(t_dir[0], 0)    

    def test_glass_does_not_block_shadow_rays(self):
        ray = Ray(vec([-1, 1, 0]), vec([1, -1, 0]))
        hit = Hit(1.0, vec([0, 0, 0]), vec([0, 1, 0]), Material(vec([0.5, 0.5, 0.5])))
        light = PointLight(vec([0, 2, 0]), vec([1, 1, 1]))
        glass_scene = Scene([Sphere(vec([0, 1, 0]), 0.2, self.glass)])
        opaque_scene = Scene([Sphere(vec([0, 1, 0]), 0.2, Material(vec([0.5, 0.5, 0.5])))])
        self.assertGreater(light.illuminate(ray, hit, glass_scene)[0], 0)
        np.testing.assert_allclose(light.illuminate(ray, hit, opaque_scene), 0)
        self.assertLess(glass_scene.intersect(Ray(vec([0, 5, 0]), vec([0, -1, 0]))).t, np.inf)


class TestFresnel(unittest.TestCase):

    def test_head_on_is_about_four_percent(self):
        self.assertAlmostEqual(schlick(1.0, 1.5), 0.04)

    def test_glancing_reflects_everything(self):
        self.assertAlmostEqual(schlick(0.0, 1.5), 1.0)

    def test_more_reflective_at_shallower_angles(self):
        self.assertLess(schlick(1.0, 1.5), schlick(0.5, 1.5))
        self.assertLess(schlick(0.5, 1.5), schlick(0.1, 1.5))


if __name__ == '__main__':
    unittest.main()
