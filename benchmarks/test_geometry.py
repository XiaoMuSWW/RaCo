"""Small numerical checks for evaluation geometry (no dataset/GPU required)."""
import unittest

import numpy as np

from evaluate import geometry, warp


class GeometryChecks(unittest.TestCase):
    def test_known_translation(self):
        p = np.array([[3., 4.], [10., 12.], [20., 22.]])
        H = np.array([[1., 0., 2.], [0., 1., 3.], [0., 0., 1.]])
        rep, i, j, error = geometry(p, warp(p, H), H, (40, 40), (40, 40))
        np.testing.assert_array_equal(rep, [1., 1., 1.])
        np.testing.assert_array_equal(i, j)
        self.assertEqual(error, 0)

    def test_non_covisible_points_do_not_reduce_repeatability(self):
        p = np.array([[3., 4.], [10., 12.], [39., 39.]])
        H = np.array([[1., 0., 2.], [0., 1., 3.], [0., 0., 1.]])
        q = warp(p[:2], H)
        rep, i, _, _ = geometry(p, q, H, (40, 40), (40, 40))
        self.assertEqual(rep, [1., 1., 1.])
        self.assertEqual(len(i), 2)

    def test_rotation_is_invertible_in_pixel_coordinates(self):
        p = np.array([[3.25, 4.75], [10.5, 12.5], [20., 22.]])
        H = np.array([[-1., 0., 511.], [0., -1., 511.], [0., 0., 1.]])
        np.testing.assert_allclose(warp(warp(p, H), H), p)
        rep, _, _, error = geometry(p, warp(p, H), H, (512, 512), (512, 512))
        self.assertEqual(rep, [1., 1., 1.])
        self.assertEqual(error, 0)


if __name__ == '__main__':
    unittest.main()
