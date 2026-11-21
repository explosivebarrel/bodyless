"""Tests for centralized projective geometry (solve/geometry.py)."""

import math
import numpy as np
import pytest

from mlbodytracking.solve.geometry import (
    draw_floor_geometry,
    focal_px,
    fov_from_focal,
    pixel_to_ray_dir,
    world_to_pixel,
)


def test_focal_orientation_invariance():
    # 1280x720 vs 720x1280 with same FOV should yield identical focal_px
    # because the physical sensor diagonal / width hasn't shrunk.
    f_land = focal_px(1280, 720, 100.0)
    f_port = focal_px(720, 1280, 100.0)
    assert math.isclose(f_land, f_port, rel_tol=1e-5)

    # Roundtrip check
    fov = fov_from_focal(1280, 720, f_land)
    assert math.isclose(fov, 100.0, abs_tol=1e-4)


def test_ray_and_world_projection_roundtrip():
    w, h = 1280, 720
    fov = 90.0
    fx = focal_px(w, h, fov)

    # Test center pixel with no pitch/roll
    ray = pixel_to_ray_dir(w / 2.0, h / 2.0, w, h, fx, fx, pitch_deg=0.0, roll_deg=0.0)
    assert np.allclose(ray, [0.0, 0.0, 1.0], atol=1e-5)

    # World point at 2.5m forward
    pt = world_to_pixel(0.0, 0.0, 2.5, w, h, fx, fx, pitch_deg=0.0, roll_deg=0.0)
    assert pt == (w // 2, h // 2)

    # Point with pitch and roll
    pitch = 15.0
    roll = -5.0
    # Pick a point in world space
    wx, wy, wz = 0.3, -0.5, 2.0
    px_coords = world_to_pixel(wx, wy, wz, w, h, fx, fx, pitch_deg=pitch, roll_deg=roll)
    assert px_coords is not None
    u, v = px_coords

    # Compute ray through that pixel
    d = pixel_to_ray_dir(u, v, w, h, fx, fx, pitch_deg=pitch, roll_deg=roll)
    # The ray direction should align with (wx, wy, wz)
    expected_dir = np.array([wx, wy, wz]) / np.linalg.norm([wx, wy, wz])
    computed_dir = d / np.linalg.norm(d)
    assert np.allclose(expected_dir, computed_dir, atol=0.02)  # within 1-2 pixels rounding


def test_draw_floor_geometry_noop_on_none():
    assert draw_floor_geometry(None, None) is None


def test_draw_floor_geometry_smoke():
    class DummySolver:
        camera_height_m = 1.2
        hip_depth_m = 2.0
        fov_deg = 100.0
        camera_pitch_deg = 10.0
        camera_roll_deg = 0.0

    img = np.zeros((720, 1280, 3), dtype=np.uint8)
    out = draw_floor_geometry(img, DummySolver())
    assert out is not None
    assert out.shape == (720, 1280, 3)
    # The floor geometry should have drawn non-zero pixels
    assert np.count_nonzero(out) > 0
