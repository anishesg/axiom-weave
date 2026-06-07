"""Rover Map — 2D occupancy grid from ultrasonic sensor + gaze-to-waypoint.

Converts polar ultrasonic readings (angle, distance) into a Cartesian
occupancy grid. Tracks rover position via dead reckoning (motor commands
+ IMU heading). Maps gaze fixation on the displayed grid to navigation
waypoints.

The grid is served as JSON over WebSocket for the frontend to render.
"""

import math
import time
import numpy as np
from collections import deque


class OccupancyGrid:
    """2D occupancy grid built from ultrasonic polar readings.

    Grid coordinate system:
      - Origin (0,0) = center of grid = rover start position
      - X = right, Y = forward
      - Cell value: 0.0 = free, 1.0 = occupied, 0.5 = unknown
    """

    def __init__(self, size_cm: int = 400, cell_cm: int = 5):
        self.size_cm = size_cm
        self.cell_cm = cell_cm
        self.grid_dim = size_cm // cell_cm
        self.grid = np.full((self.grid_dim, self.grid_dim), 0.5)
        self._decay_rate = 0.002

    def update_from_polar(self, angle_deg: float, distance_cm: float,
                          rover_x: float, rover_y: float, rover_heading: float):
        """Integrate one ultrasonic reading into the grid.

        Uses ray marching: cells along the ray are marked free,
        the endpoint cell is marked occupied (if distance < max range).
        """
        if distance_cm < 0:
            return

        abs_angle = math.radians(rover_heading + angle_deg - 90)

        ray_len = min(distance_cm, 300)
        steps = max(int(ray_len / self.cell_cm), 1)

        for i in range(steps):
            d = i * self.cell_cm
            wx = rover_x + d * math.cos(abs_angle)
            wy = rover_y + d * math.sin(abs_angle)
            gx, gy = self._world_to_grid(wx, wy)
            if 0 <= gx < self.grid_dim and 0 <= gy < self.grid_dim:
                self.grid[gy, gx] = max(0.0, self.grid[gy, gx] - 0.1)

        if distance_cm < 300:
            wx = rover_x + distance_cm * math.cos(abs_angle)
            wy = rover_y + distance_cm * math.sin(abs_angle)
            gx, gy = self._world_to_grid(wx, wy)
            if 0 <= gx < self.grid_dim and 0 <= gy < self.grid_dim:
                self.grid[gy, gx] = min(1.0, self.grid[gy, gx] + 0.3)

    def decay(self):
        """Slowly decay grid toward unknown (0.5) to handle moving objects."""
        self.grid += self._decay_rate * (0.5 - self.grid)

    def _world_to_grid(self, wx: float, wy: float) -> tuple[int, int]:
        cx = int(wx / self.cell_cm + self.grid_dim / 2)
        cy = int(wy / self.cell_cm + self.grid_dim / 2)
        return cx, cy

    def grid_to_world(self, gx: int, gy: int) -> tuple[float, float]:
        wx = (gx - self.grid_dim / 2) * self.cell_cm
        wy = (gy - self.grid_dim / 2) * self.cell_cm
        return wx, wy

    def is_free(self, wx: float, wy: float, threshold: float = 0.3) -> bool:
        gx, gy = self._world_to_grid(wx, wy)
        if 0 <= gx < self.grid_dim and 0 <= gy < self.grid_dim:
            return self.grid[gy, gx] < threshold
        return False

    def get_serializable(self, rover_x: float, rover_y: float,
                         waypoint: dict = None) -> dict:
        """Return grid state as JSON-serializable dict for frontend."""
        occupied = []
        free = []
        for y in range(self.grid_dim):
            for x in range(self.grid_dim):
                val = self.grid[y, x]
                if val > 0.6:
                    occupied.append([x, y, round(float(val), 2)])
                elif val < 0.3:
                    free.append([x, y])

        rx, ry = self._world_to_grid(rover_x, rover_y)
        result = {
            "grid_dim": self.grid_dim,
            "cell_cm": self.cell_cm,
            "rover": [rx, ry],
            "occupied": occupied,
            "free_count": len(free),
        }
        if waypoint:
            wx, wy = self._world_to_grid(waypoint["x"], waypoint["y"])
            result["waypoint"] = [wx, wy]
        return result


class RoverPoseTracker:
    """Dead reckoning pose tracker using motor commands + optional IMU heading."""

    def __init__(self):
        self.x = 0.0
        self.y = 0.0
        self.heading = 90.0  # degrees, 90 = facing forward (+Y)
        self._last_update = time.time()

        self._speed_scale = 15.0  # cm/s at PWM 200
        self._turn_rate = 90.0    # deg/s during pivot

    def update_from_motors(self, left_speed: int, right_speed: int):
        now = time.time()
        dt = min(now - self._last_update, 0.5)
        self._last_update = now

        avg_speed = (left_speed + right_speed) / 2.0
        diff = right_speed - left_speed

        if avg_speed > 10:
            v = (avg_speed / 200.0) * self._speed_scale
            rad = math.radians(self.heading)
            self.x += v * math.cos(rad) * dt
            self.y += v * math.sin(rad) * dt

        if abs(diff) > 10:
            turn = (diff / 200.0) * self._turn_rate * dt
            self.heading = (self.heading + turn) % 360

    def update_heading_from_imu(self, gyro_z: float, dt: float):
        """Correct heading using gyroscope yaw rate (deg/s)."""
        self.heading = (self.heading + gyro_z * dt) % 360

    def get_pose(self) -> dict:
        return {"x": self.x, "y": self.y, "heading": self.heading}


class GazeWaypointMapper:
    """Maps gaze position on the displayed 2D map to a world-coordinate waypoint.

    The frontend renders the occupancy grid as a visual map. When the user
    fixates on a point, this class converts the gaze (screen-space) to the
    corresponding world coordinate on the map.
    """

    def __init__(self, grid: OccupancyGrid):
        self._grid = grid
        self._map_bounds = None  # (x, y, w, h) of map element on screen
        self._current_waypoint = None
        self._waypoint_history = deque(maxlen=20)

    def set_map_bounds(self, x: int, y: int, w: int, h: int):
        """Set the screen-space bounds of the map element."""
        self._map_bounds = (x, y, w, h)

    def gaze_to_waypoint(self, screen_x: float, screen_y: float,
                         screen_w: float, screen_h: float) -> dict | None:
        """Convert normalized gaze position to world waypoint.

        Returns {"x": world_x, "y": world_y, "grid_x": gx, "grid_y": gy}
        or None if gaze is outside the map.
        """
        if self._map_bounds:
            mx, my, mw, mh = self._map_bounds
            px = screen_x * screen_w
            py = screen_y * screen_h
            if not (mx <= px <= mx + mw and my <= py <= my + mh):
                return None
            norm_x = (px - mx) / mw
            norm_y = (py - my) / mh
        else:
            norm_x = screen_x
            norm_y = screen_y

        gx = int(norm_x * self._grid.grid_dim)
        gy = int((1 - norm_y) * self._grid.grid_dim)  # flip Y
        gx = max(0, min(gx, self._grid.grid_dim - 1))
        gy = max(0, min(gy, self._grid.grid_dim - 1))

        wx, wy = self._grid.grid_to_world(gx, gy)

        if self._grid.grid[gy, gx] > 0.6:
            return None

        waypoint = {"x": wx, "y": wy, "grid_x": gx, "grid_y": gy}
        self._current_waypoint = waypoint
        self._waypoint_history.append(waypoint)
        return waypoint

    @property
    def current_waypoint(self) -> dict | None:
        return self._current_waypoint

    def clear(self):
        self._current_waypoint = None


class PathPlanner:
    """Simple A* path planner on the occupancy grid."""

    def __init__(self, grid: OccupancyGrid):
        self._grid = grid

    def plan(self, start_x: float, start_y: float,
             goal_x: float, goal_y: float) -> list[tuple[float, float]]:
        """Plan a path from start to goal in world coordinates.

        Returns list of (world_x, world_y) waypoints.
        """
        sx, sy = self._grid._world_to_grid(start_x, start_y)
        gx, gy = self._grid._world_to_grid(goal_x, goal_y)

        sx = max(0, min(sx, self._grid.grid_dim - 1))
        sy = max(0, min(sy, self._grid.grid_dim - 1))
        gx = max(0, min(gx, self._grid.grid_dim - 1))
        gy = max(0, min(gy, self._grid.grid_dim - 1))

        path_grid = self._astar(sx, sy, gx, gy)
        if not path_grid:
            return [(goal_x, goal_y)]

        path_world = []
        for px, py in path_grid[::3]:
            wx, wy = self._grid.grid_to_world(px, py)
            path_world.append((wx, wy))
        path_world.append((goal_x, goal_y))
        return path_world

    def _astar(self, sx: int, sy: int, gx: int, gy: int) -> list[tuple[int, int]]:
        import heapq
        dim = self._grid.grid_dim
        grid = self._grid.grid

        open_set = [(0, sx, sy)]
        came_from = {}
        g_score = {(sx, sy): 0}
        closed = set()

        while open_set:
            _, cx, cy = heapq.heappop(open_set)
            if (cx, cy) in closed:
                continue
            closed.add((cx, cy))

            if cx == gx and cy == gy:
                path = []
                pos = (gx, gy)
                while pos in came_from:
                    path.append(pos)
                    pos = came_from[pos]
                path.append((sx, sy))
                return list(reversed(path))

            for dx, dy in [(-1,0),(1,0),(0,-1),(0,1),(-1,-1),(-1,1),(1,-1),(1,1)]:
                nx, ny = cx + dx, cy + dy
                if not (0 <= nx < dim and 0 <= ny < dim):
                    continue
                if grid[ny, nx] > 0.5:
                    continue
                cost = 1.414 if abs(dx) + abs(dy) == 2 else 1.0
                cost += grid[ny, nx] * 3.0
                ng = g_score[(cx, cy)] + cost
                if ng < g_score.get((nx, ny), float('inf')):
                    g_score[(nx, ny)] = ng
                    h = math.sqrt((nx - gx)**2 + (ny - gy)**2)
                    heapq.heappush(open_set, (ng + h, nx, ny))
                    came_from[(nx, ny)] = (cx, cy)

        return []

    def next_heading(self, rover_x: float, rover_y: float,
                     target_x: float, target_y: float) -> float:
        """Compute desired heading from rover to next waypoint."""
        dx = target_x - rover_x
        dy = target_y - rover_y
        return math.degrees(math.atan2(dy, dx)) % 360

    def distance_to(self, rover_x: float, rover_y: float,
                    target_x: float, target_y: float) -> float:
        return math.sqrt((target_x - rover_x)**2 + (target_y - rover_y)**2)
