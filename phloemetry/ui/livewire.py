"""Magnetic lasso (livewire / intelligent scissors).

Given a grayscale image, this finds the minimum-cost path between an anchor point
and the cursor along image **edges**, so an outline "snaps" to nearby boundaries
as the user moves the mouse. Cost is low where the intensity gradient is high
(strong edge), so Dijkstra prefers to travel along edges.

For responsiveness on large SEM images, path-finding runs on a **downscaled grid**
(the returned points are scaled back to full-resolution image coordinates) and the
search is **bounded** to a box around the anchor and cursor. Both keep each
mouse-move update to a few milliseconds.
"""

from __future__ import annotations

import heapq

import cv2
import numpy as np


class LiveWire:
    def __init__(self, max_grid_dim: int = 900, search_margin: int = 48):
        self._cost: np.ndarray | None = None      # per-pixel traversal cost (grid)
        self._scale = 1.0                          # grid_px = image_px * scale
        self._h = self._w = 0
        self.max_grid_dim = max_grid_dim
        self.search_margin = search_margin
        self._seed_grid: tuple[int, int] | None = None

    # ------------------------------------------------------------------ #
    def set_image(self, gray: np.ndarray) -> None:
        h, w = gray.shape[:2]
        self._scale = min(1.0, self.max_grid_dim / max(h, w))
        gh, gw = max(1, int(round(h * self._scale))), max(1, int(round(w * self._scale)))
        small = cv2.resize(gray, (gw, gh), interpolation=cv2.INTER_AREA)
        small = cv2.GaussianBlur(small, (0, 0), 1.0)
        gx = cv2.Sobel(small, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(small, cv2.CV_32F, 0, 1, ksize=3)
        grad = np.hypot(gx, gy)
        gmax = float(grad.max()) or 1.0
        # Low cost on strong edges; small floor so weak areas remain traversable.
        self._cost = (1.0 - grad / gmax).astype(np.float32) + 0.05
        self._h, self._w = gh, gw

    @property
    def ready(self) -> bool:
        return self._cost is not None

    def _to_grid(self, x: float, y: float) -> tuple[int, int]:
        gx = int(round(x * self._scale))
        gy = int(round(y * self._scale))
        return (min(max(gx, 0), self._w - 1), min(max(gy, 0), self._h - 1))

    def _to_image(self, gx: int, gy: int) -> tuple[float, float]:
        return (gx / self._scale, gy / self._scale)

    # ------------------------------------------------------------------ #
    def set_seed(self, x: float, y: float) -> None:
        self._seed_grid = self._to_grid(x, y)

    def path_to(self, x: float, y: float) -> list[tuple[float, float]]:
        """Minimum-cost path (image coords) from the current seed to (x, y)."""
        if self._cost is None or self._seed_grid is None:
            return []
        sx, sy = self._seed_grid
        tx, ty = self._to_grid(x, y)

        # Bounded search window around seed + target.
        m = self.search_margin
        x0, x1 = max(0, min(sx, tx) - m), min(self._w - 1, max(sx, tx) + m)
        y0, y1 = max(0, min(sy, ty) - m), min(self._h - 1, max(sy, ty) + m)
        sub = self._cost[y0:y1 + 1, x0:x1 + 1]
        sh, sw = sub.shape
        src = (sy - y0) * sw + (sx - x0)
        dst = (ty - y0) * sw + (tx - x0)

        dist = np.full(sh * sw, np.inf, dtype=np.float64)
        prev = np.full(sh * sw, -1, dtype=np.int64)
        dist[src] = 0.0
        pq: list[tuple[float, int]] = [(0.0, src)]
        neighbors = ((-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
                     (-1, -1, 1.41421356), (-1, 1, 1.41421356),
                     (1, -1, 1.41421356), (1, 1, 1.41421356))
        while pq:
            d, node = heapq.heappop(pq)
            if node == dst:
                break
            if d > dist[node]:
                continue
            ny, nx = divmod(node, sw)
            for dxn, dyn, step in neighbors:
                cx, cy = nx + dxn, ny + dyn
                if 0 <= cx < sw and 0 <= cy < sh:
                    nnode = cy * sw + cx
                    nd = d + step * float(sub[cy, cx])
                    if nd < dist[nnode]:
                        dist[nnode] = nd
                        prev[nnode] = node
                        heapq.heappush(pq, (nd, nnode))

        if not np.isfinite(dist[dst]):
            return [self._to_image(tx, ty)]
        # Reconstruct and map back to full-resolution image coordinates.
        path, node = [], dst
        while node != -1:
            gy_, gx_ = divmod(node, sw)
            path.append(self._to_image(gx_ + x0, gy_ + y0))
            if node == src:
                break
            node = prev[node]
        path.reverse()
        return path

    def reset(self) -> None:
        self._seed_grid = None
