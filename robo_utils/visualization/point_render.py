"""Still images of point clouds for figures (numpy + PIL; no window, no GPU).

render_point_cloud   each point drawn as a small lit sphere, seen by a perspective camera that
                     orbits the cloud's center (z up); anti-aliased by supersampling
height_colors        per-point colors blended from a low to a high color by height (z)
"""

import numpy as np
from PIL import Image


def height_colors(
    points: np.ndarray, low_rgb: tuple[int, int, int], high_rgb: tuple[int, int, int]
) -> np.ndarray:
    """(P, 3) uint8 colors: `low_rgb` at the cloud's lowest z, `high_rgb` at its highest.

    points (P, 3)."""
    z = points[:, 2]
    t = (z - z.min()) / max(float(np.ptp(z)), 1e-9)
    low, high = np.asarray(low_rgb, dtype=np.float64), np.asarray(high_rgb, dtype=np.float64)
    return np.round(low + t[:, None] * (high - low)).astype(np.uint8)


def _camera_basis(azimuth_deg: float, elevation_deg: float) -> tuple[np.ndarray, ...]:
    """Unit vectors (to the camera, right, up) for a camera orbiting at the given angles, z up."""
    az, el = np.radians(azimuth_deg), np.radians(elevation_deg)
    back = np.array([np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)])
    right = np.cross(-back, [0.0, 0.0, 1.0])
    right /= np.linalg.norm(right)
    up = np.cross(right, -back)
    return back, right, up


def render_point_cloud(
    points: np.ndarray,
    colors: np.ndarray,
    azimuth_deg: float,
    elevation_deg: float,
    size: int,
    point_px: float,
    background: tuple[int, int, int] = (255, 255, 255),
    fov_deg: float = 30.0,
    margin: float = 0.04,
    supersample: int = 3,
    light: tuple[float, float, float] = (-0.45, 0.65, 0.6),
    depth_fade: float = 0.25,
) -> np.ndarray:
    """(H, W, 3) uint8 image of the cloud, its long side `size` px, the cloud filling it but for
    `margin` (a fraction of `size`) on every side.

    points (P, 3) [m], colors (P, 3) uint8. The camera looks at the cloud's bounding-box center from
    `azimuth_deg` (from +x toward +y) and `elevation_deg` (above the xy plane), far enough that the
    cloud fills a `fov_deg` view. Every point is a sphere `point_px` px in radius (in the output),
    shaded by `light` (camera frame: x right, y up, z toward the camera) with ambient, diffuse and
    specular terms; points further away are faded toward the background by up to `depth_fade`."""
    if points.ndim != 2 or points.shape[1] != 3 or colors.shape != points.shape:
        raise ValueError(f"points {points.shape} and colors {colors.shape} must both be (P, 3)")
    if point_px <= 0 or size <= 0 or supersample < 1:
        raise ValueError("size, point_px and supersample must be positive")
    center = (points.min(0) + points.max(0)) / 2
    radius = float(np.linalg.norm(points - center, axis=1).max())
    back, right, up = _camera_basis(azimuth_deg, elevation_deg)
    eye = center + back * radius / np.sin(np.radians(fov_deg) / 2)
    rel = points - eye
    depth = -(rel @ back)  # (P,) distance along the view direction, > 0
    u, v = (rel @ right) / depth, (rel @ up) / depth  # image plane, v up

    s = supersample
    span = max(float(np.ptp(u)), float(np.ptp(v)))
    scale = size * s * (1 - 2 * margin) / span  # supersampled px per image-plane unit
    pad = margin * size * s
    width = int(np.ceil(np.ptp(u) * scale + 2 * pad))
    height = int(np.ceil(np.ptp(v) * scale + 2 * pad))
    px = (u - u.min()) * scale + pad
    py = (v.max() - v) * scale + pad  # rows go down
    r = point_px * s

    # one sphere: pixel offsets inside radius r, their normals and shading (camera frame)
    k = int(np.ceil(r))
    dy, dx = np.mgrid[-k : k + 1, -k : k + 1]
    inside = dx**2 + dy**2 <= r**2
    dx, dy = dx[inside].astype(np.float64), dy[inside].astype(np.float64)
    nz = np.sqrt(np.clip(1 - (dx**2 + dy**2) / r**2, 0.0, 1.0))
    normal = np.stack([dx / r, -dy / r, nz], 1)  # (O, 3)
    to_light = np.asarray(light, dtype=np.float64)
    to_light /= np.linalg.norm(to_light)
    half = to_light + np.array([0.0, 0.0, 1.0])
    half /= np.linalg.norm(half)
    diffuse = np.clip(normal @ to_light, 0.0, None)
    specular = np.clip(normal @ half, 0.0, None) ** 40
    shade = 0.42 + 0.58 * diffuse  # (O,)

    # every (point, offset) pixel; the nearest surface wins (z-buffer by sorting)
    cx, cy = np.round(px).astype(np.int64), np.round(py).astype(np.int64)
    col = cx[:, None] + dx.astype(np.int64)[None]
    row = cy[:, None] + dy.astype(np.int64)[None]
    world_r = r * depth / (scale * 1.0)  # sphere radius [m] at each point's depth (approx.)
    z = depth[:, None] - world_r[:, None] * nz[None]  # (P, O)
    ok = (col >= 0) & (col < width) & (row >= 0) & (row < height)
    pixel = (row * width + col)[ok]
    z, which = z[ok], np.broadcast_to(np.arange(len(dx)), ok.shape)[ok]
    owner = np.broadcast_to(np.arange(len(points))[:, None], ok.shape)[ok]
    order = np.lexsort((z, pixel))
    pixel, which, owner = pixel[order], which[order], owner[order]
    first = np.ones(len(pixel), dtype=bool)
    first[1:] = pixel[1:] != pixel[:-1]
    pixel, which, owner = pixel[first], which[first], owner[first]

    fade = (depth[owner] - depth.min()) / max(float(np.ptp(depth)), 1e-9) * depth_fade
    bg = np.asarray(background, dtype=np.float64)
    rgb = colors[owner].astype(np.float64) * shade[which, None] + 255 * 0.35 * specular[which, None]
    rgb = rgb * (1 - fade[:, None]) + bg * fade[:, None]
    image = np.empty((height * width, 3), dtype=np.float64)
    image[:] = bg
    image[pixel] = np.clip(rgb, 0, 255)
    big = Image.fromarray(image.reshape(height, width, 3).astype(np.uint8))
    out = big.resize((max(1, round(width / s)), max(1, round(height / s))), Image.Resampling.BOX)
    return np.asarray(out)
