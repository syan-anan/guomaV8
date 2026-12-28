# -*- coding: utf-8 -*-
"""Optimized Drawing Canvas Solver (1015) - Path following/Skeletonization"""
import cv2, numpy as np

class DrawingCanvasSolver:
    def load_cv(self, src):
        from solver.utils import load_to_cv
        return load_to_cv(src)

    def solve(self, src):
        from collections import deque
        from skimage.morphology import skeletonize
        img = self.load_cv(src)
        if img is None:
            return {"code": -102, "error": "image decode failed"}
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        mask = (gray < 200).astype(np.uint8)
        count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, 8)
        if count <= 1:
            return {"code": -1, "error": "no_drawing_found"}
        component = 1 + int(np.argmax(stats[1:, 4]))
        sk = skeletonize(labels == component)
        ys, xs = np.nonzero(sk)
        if len(xs) < 12:
            return {"code": -2, "error": "drawing_path_too_short"}
        height, width = sk.shape
        def farthest(start):
            parents = {start: None}
            queue = deque([start])
            end = start
            while queue:
                end = queue.popleft()
                x, y = end
                for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1), (1, 1), (1, -1), (-1, 1), (-1, -1)):
                    point = (x + dx, y + dy)
                    if 0 <= point[0] < width and 0 <= point[1] < height and sk[point[1], point[0]] and point not in parents:
                        parents[point] = end
                        queue.append(point)
            return end, parents
        start, _ = farthest((int(xs[0]), int(ys[0])))
        end, parents = farthest(start)
        path = [end]
        while path[-1] != start:
            path.append(parents[path[-1]])
        path.reverse()
        simplified = cv2.approxPolyDP(np.asarray(path, np.float32).reshape(-1, 1, 2), 1.0, False).reshape(-1, 2)
        points = [[round(float(x), 1), round(float(y), 1)] for x, y in simplified]
        return {"code": 0, "type": "drawing", "engine": "drawing_skeleton", "data": {
            "path": points, "start": points[0], "end": points[-1], "count": len(points)}}
