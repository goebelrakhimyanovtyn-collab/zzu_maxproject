import heapq
import math
import numpy as np


class ShoppingMapEnv:
    """
    超市二维地图环境。
    负责物理坐标（米）与栅格坐标的转换，并管理货架障碍与缓冲区。
    """

    def __init__(self, width_m, height_m, resolution=0.5):
        self.res = resolution
        self.cols = int(width_m / self.res)
        self.rows = int(height_m / self.res)

        # 0: 可通行, 1: 膨胀缓冲区, 2: 实体货架
        self.grid = np.zeros((self.rows, self.cols), dtype=np.int8)
        self.poi_db = {}

    def add_shelf_obstacle(self, x_min, y_min, x_max, y_max, inflation_m=0.3):
        c_min = max(0, int(x_min / self.res))
        c_max = min(self.cols - 1, int(x_max / self.res))
        r_min = max(0, int(y_min / self.res))
        r_max = min(self.rows - 1, int(y_max / self.res))

        for r in range(r_min, r_max + 1):
            for c in range(c_min, c_max + 1):
                self.grid[r, c] = 2

        inf_steps = math.ceil(inflation_m / self.res)
        for r in range(max(0, r_min - inf_steps), min(self.rows, r_max + inf_steps + 1)):
            for c in range(max(0, c_min - inf_steps), min(self.cols, c_max + inf_steps + 1)):
                if self.grid[r, c] == 0:
                    self.grid[r, c] = 1

    def add_poi(self, name, x, y):
        self.poi_db[name] = (x, y)

    def is_valid_grid(self, r, c):
        if r < 0 or r >= self.rows or c < 0 or c >= self.cols:
            return False
        return self.grid[r, c] == 0

    def m2g(self, x, y):
        return int(y / self.res), int(x / self.res)

    def g2m(self, r, c):
        return c * self.res + self.res / 2.0, r * self.res + self.res / 2.0


class AStarNode:
    def __init__(self, r, c, cost, heuristic):
        self.r = r
        self.c = c
        self.cost = cost
        self.heuristic = heuristic

    def __lt__(self, other):
        return (self.cost + self.heuristic) < (other.cost + other.heuristic)


class AStarPlanner:
    def __init__(self, map_env: ShoppingMapEnv):
        self.env = map_env
        self.motions = [
            (-1, 0, 1.0),
            (1, 0, 1.0),
            (0, -1, 1.0),
            (0, 1, 1.0),
            (-1, -1, math.sqrt(2)),
            (-1, 1, math.sqrt(2)),
            (1, -1, math.sqrt(2)),
            (1, 1, math.sqrt(2)),
        ]

    def plan(self, start_m, goal_m):
        sr, sc = self.env.m2g(start_m[0], start_m[1])
        gr, gc = self.env.m2g(goal_m[0], goal_m[1])

        sr = max(0, min(self.env.rows - 1, sr))
        sc = max(0, min(self.env.cols - 1, sc))
        gr = max(0, min(self.env.rows - 1, gr))
        gc = max(0, min(self.env.cols - 1, gc))

        # 起点落在障碍上时，自动吸附到最近可通行位置。
        snapped_start_m = start_m
        if not self.env.is_valid_grid(sr, sc):
            snapped_start = self._find_nearest_valid_grid(sr, sc, max_radius=12)
            if snapped_start is None:
                snapped_start = self._find_nearest_valid_grid_global(sr, sc)
            if snapped_start is None:
                return None
            sr, sc = snapped_start
            snapped_start_m = self.env.g2m(sr, sc)

        # 目标点落在货架上时，自动吸附到最近可通行位置。
        snapped_goal_m = goal_m
        if not self.env.is_valid_grid(gr, gc):
            snapped = self._find_nearest_valid_grid(gr, gc, max_radius=12)
            if snapped is None:
                snapped = self._find_nearest_valid_grid_global(gr, gc)
            if snapped is None:
                return None
            gr, gc = snapped
            snapped_goal_m = self.env.g2m(gr, gc)

        open_set = []
        closed_set = set()
        came_from = {}
        g_score = {(sr, sc): 0.0}

        def calc_h(r, c):
            dx = abs(gr - r)
            dy = abs(gc - c)
            return (dx + dy) + (math.sqrt(2) - 2) * min(dx, dy)

        heapq.heappush(open_set, AStarNode(sr, sc, 0.0, calc_h(sr, sc)))

        while open_set:
            current = heapq.heappop(open_set)

            if (current.r, current.c) == (gr, gc):
                path_grid = []
                curr_node = (gr, gc)
                while curr_node in came_from:
                    path_grid.append(curr_node)
                    curr_node = came_from[curr_node]
                path_grid.append((sr, sc))
                path_grid.reverse()

                path_m = [self.env.g2m(r, c) for r, c in path_grid]
                path_m[0] = snapped_start_m
                path_m[-1] = snapped_goal_m

                if len(path_m) > 2:
                    smoothed = [path_m[0]]
                    for i in range(1, len(path_m) - 1):
                        px = (path_m[i - 1][0] + path_m[i][0] + path_m[i + 1][0]) / 3.0
                        py = (path_m[i - 1][1] + path_m[i][1] + path_m[i + 1][1]) / 3.0
                        smoothed.append((px, py))
                    smoothed.append(path_m[-1])
                    return smoothed

                return path_m

            closed_set.add((current.r, current.c))

            for dr, dc, dcost in self.motions:
                nr, nc = current.r + dr, current.c + dc

                if not self.env.is_valid_grid(nr, nc) or (nr, nc) in closed_set:
                    continue

                # 禁止斜向穿墙。
                if dr != 0 and dc != 0:
                    if not self.env.is_valid_grid(current.r + dr, current.c) or not self.env.is_valid_grid(current.r, current.c + dc):
                        continue

                tentative_g = g_score[(current.r, current.c)] + dcost
                if (nr, nc) not in g_score or tentative_g < g_score[(nr, nc)]:
                    g_score[(nr, nc)] = tentative_g
                    came_from[(nr, nc)] = (current.r, current.c)
                    heapq.heappush(open_set, AStarNode(nr, nc, tentative_g, calc_h(nr, nc)))

        return None

    def _find_nearest_valid_grid(self, r0, c0, max_radius=12):
        best = None
        best_dist2 = None
        for radius in range(1, max_radius + 1):
            r_min = max(0, r0 - radius)
            r_max = min(self.env.rows - 1, r0 + radius)
            c_min = max(0, c0 - radius)
            c_max = min(self.env.cols - 1, c0 + radius)

            for r in range(r_min, r_max + 1):
                for c in range(c_min, c_max + 1):
                    if r not in (r_min, r_max) and c not in (c_min, c_max):
                        continue
                    if not self.env.is_valid_grid(r, c):
                        continue

                    dist2 = (r - r0) * (r - r0) + (c - c0) * (c - c0)
                    if best_dist2 is None or dist2 < best_dist2:
                        best_dist2 = dist2
                        best = (r, c)

            if best is not None:
                return best

        return None

    def _find_nearest_valid_grid_global(self, r0, c0):
        best = None
        best_dist2 = None
        for r in range(self.env.rows):
            for c in range(self.env.cols):
                if not self.env.is_valid_grid(r, c):
                    continue
                dist2 = (r - r0) * (r - r0) + (c - c0) * (c - c0)
                if best_dist2 is None or dist2 < best_dist2:
                    best_dist2 = dist2
                    best = (r, c)
        return best


def draw_console_map(env: ShoppingMapEnv, path, start_m, goal_m):
    sr, sc = env.m2g(start_m[0], start_m[1])
    gr, gc = env.m2g(goal_m[0], goal_m[1])

    path_grids = set([env.m2g(x, y) for x, y in path]) if path else set()

    print("\n========= 超市二维地图导航避障预览 =========")
    for r in range(env.rows - 1, -1, -1):
        row_str = ""
        for c in range(env.cols):
            if r == sr and c == sc:
                row_str += " S "
            elif r == gr and c == gc:
                row_str += " G "
            elif (r, c) in path_grids:
                row_str += " * "
            elif env.grid[r, c] == 2:
                row_str += "###"
            elif env.grid[r, c] == 1:
                row_str += "+++"
            else:
                row_str += " . "
        print(row_str)
    print("========================================\n")
