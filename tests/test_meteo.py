"""Tests for `geeet.meteo`."""

import unittest

import numpy as np

from geeet.meteo import compute_met_params, teten


class TestMetParams(unittest.TestCase):

    def test_delta_is_slope_of_saturation_curve(self):
        """delta depends on the air temperature only, not on the dewpoint."""
        Ta = np.array([293.0, 303.0, 303.0])
        Td = np.array([274.0, 283.0, 303.0])
        P = np.array([95500.0, 95500.0, 95500.0])
        delta = compute_met_params(Ta, Td, P)[4]
        h = 0.01
        expected = (teten(Ta + h) - teten(Ta - h)) / (2 * h)
        np.testing.assert_allclose(delta, expected, rtol=1e-6)


if __name__ == "__main__":
    unittest.main()
