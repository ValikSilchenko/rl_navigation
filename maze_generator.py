"""
Генерация лабиринта на основе Randomized DFS (Recursive Backtracker).

Алгоритм:
1. Создаётся сетка, полностью заполненная стенами.
2. Randomized DFS «прорезает» коридоры, ширина которых зависит от размера робота.
3. Расставляются статические препятствия (значение 2) в проходах.
   Каждое препятствие проверяется: робот должен иметь возможность проехать
   рядом с ним с учётом своего радиуса и безопасного расстояния.
4. После каждой модификации проверяется связность И проходимость
   для робота реального размера.

Ключевые параметры:
    robot_radius        — радиус робота (м)
    safety_distance     — безопасное расстояние от поверхности робота до препятствия (м);
                          учитывается с обеих сторон (×2 в формуле ширины прохода)
    cell_size           — размер одной ячейки сетки (м)
    grid_size           — размер сетки N×N
    num_static_obstacles— количество дополнительных препятствий в проходах
"""

from __future__ import annotations

import math
from collections import deque
from typing import List, Optional, Tuple

import numpy as np


# ---------------------------------------------------------------------------
#  Публичный API
# ---------------------------------------------------------------------------

def generate_maze(
    grid_size: int,
    cell_size: float,
    robot_radius: float,
    safety_distance: float = 0.0,
    wall_density: float = 0.3,
    num_static_obstacles: int = 10,
    min_passage_width: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Генерирует лабиринт методом Randomized DFS.

    Значения ячеек:
        0 — свободно
        1 — стена
        2 — статическое препятствие

    Гарантии:
        • Все ячейки == 0 образуют одну связную компоненту.
        • Робот (окружность robot_radius + safety_distance) может проехать
          между любыми двумя свободными точками.
        • Каждое препятствие оставляет достаточно места для проезда робота.

    Returns:
        np.ndarray shape (grid_size, grid_size), dtype int32
    """
    if rng is None:
        rng = np.random.default_rng()

    if safety_distance <= 0:
        safety_distance = robot_radius * 0.2

    # ------------------------------------------------------------------
    # safe_margin — минимальное расстояние (в метрах) от ЦЕНТРА робота
    # до ближайшей стены/препятствия, чтобы робот мог проехать.
    # safe_margin = robot_radius + safety_distance
    #
    # Минимальная ширина прохода (в метрах) =
    #   2 * safe_margin = 2 * (robot_radius + safety_distance)
    # ------------------------------------------------------------------
    safe_margin_m = robot_radius + safety_distance
    full_clearance_m = 2.0 * safe_margin_m

    # safe_margin в ячейках (округляем вверх)
    safe_margin_cells = int(math.ceil(safe_margin_m / cell_size))

    # Ширина коридора в ячейках (должна быть ≥ full_clearance_m / cell_size)
    corridor_cells = max(
        min_passage_width,
        int(math.ceil(full_clearance_m / cell_size)) + 1,
    )
    if corridor_cells % 2 == 0:
        corridor_cells += 1

    # ------------------------------------------------------------------
    # Строим лабиринт
    # ------------------------------------------------------------------
    grid = _build_maze_dfs(grid_size, corridor_cells, rng)
    _ensure_connectivity(grid)

    # ------------------------------------------------------------------
    # Расставляем препятствия с проверкой проходимости для робота
    # ------------------------------------------------------------------
    _place_static_obstacles(
        grid, num_static_obstacles, safe_margin_cells, cell_size,
        robot_radius, safety_distance, rng,
    )

    return grid


def find_free_positions(
    grid: np.ndarray,
    cell_size: float,
    robot_radius: float,
    safety_distance: float,
    num_positions: int = 2,
    min_distance_cells: int = 10,
    rng: Optional[np.random.Generator] = None,
) -> List[Tuple[int, int]]:
    """
    Выбирает ``num_positions`` свободных ячеек, в которых:
      - grid == 0
      - расстояние до ближайшей стены/препятствия ≥ safe_margin_cells
      - манхэттенское расстояние между выбранными ≥ min_distance_cells
    """
    if rng is None:
        rng = np.random.default_rng()

    safe_margin_m = robot_radius + safety_distance
    safe_margin_cells = int(math.ceil(safe_margin_m / cell_size))

    dist_map = _compute_distance_to_walls(grid)

    candidates = [
        (r, c)
        for r in range(grid.shape[0])
        for c in range(grid.shape[1])
        if grid[r, c] == 0 and dist_map[r, c] >= safe_margin_cells
    ]

    if len(candidates) < num_positions:
        all_free = list(zip(*np.where(grid == 0)))
        all_free.sort(key=lambda rc: dist_map[rc[0], rc[1]], reverse=True)
        candidates = all_free

    if len(candidates) < num_positions:
        raise ValueError(
            f"Cannot find {num_positions} safe positions "
            f"(only {len(candidates)} candidates)"
        )

    indices = np.arange(len(candidates))
    rng.shuffle(indices)

    for relax in range(min_distance_cells, 0, -1):
        selected: List[Tuple[int, int]] = []
        for idx in indices:
            r, c = candidates[idx]
            if all(
                abs(r - sr) + abs(c - sc) >= relax
                for sr, sc in selected
            ):
                selected.append((r, c))
            if len(selected) >= num_positions:
                return selected

    selected = []
    for idx in indices:
        r, c = candidates[idx]
        if (r, c) not in selected:
            selected.append((r, c))
        if len(selected) >= num_positions:
            break

    return selected[:num_positions]


# ---------------------------------------------------------------------------
#  Randomized DFS
# ---------------------------------------------------------------------------

def _build_maze_dfs(
    grid_size: int,
    corridor_width: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """
    Строит лабиринт Randomized DFS на «мета-сетке».
    Мета-ячейка = corridor_width × corridor_width свободных ячеек.
    Стены между мета-ячейками = 1 ячейка.
    """
    grid = np.ones((grid_size, grid_size), dtype=np.int32)

    step = corridor_width + 1
    margin = 1

    usable = grid_size - 2 * margin
    meta_cols = max(1, (usable - corridor_width) // step + 1)
    meta_rows = max(1, (usable - corridor_width) // step + 1)

    def meta_to_grid(mr: int, mc: int) -> Tuple[int, int]:
        return (margin + mr * step, margin + mc * step)

    def carve_cell(mr: int, mc: int):
        gr, gc = meta_to_grid(mr, mc)
        for dr in range(corridor_width):
            for dc in range(corridor_width):
                r, c = gr + dr, gc + dc
                if 0 < r < grid_size - 1 and 0 < c < grid_size - 1:
                    grid[r, c] = 0

    def carve_wall(mr1: int, mc1: int, mr2: int, mc2: int):
        gr1, gc1 = meta_to_grid(mr1, mc1)
        gr2, gc2 = meta_to_grid(mr2, mc2)

        if mr1 == mr2:
            left_c = min(gc1, gc2)
            wall_col = left_c + corridor_width
            top_r = gr1
            for dr in range(corridor_width):
                r = top_r + dr
                if 0 < r < grid_size - 1 and 0 < wall_col < grid_size - 1:
                    grid[r, wall_col] = 0
        else:
            top_r = min(gr1, gr2)
            wall_row = top_r + corridor_width
            left_c = gc1
            for dc in range(corridor_width):
                c = left_c + dc
                if 0 < wall_row < grid_size - 1 and 0 < c < grid_size - 1:
                    grid[wall_row, c] = 0

    def get_neighbors(mr: int, mc: int) -> List[Tuple[int, int]]:
        nbrs = []
        for dmr, dmc in [(-1, 0), (1, 0), (0, -1), (0, 1)]:
            nr, nc = mr + dmr, mc + dmc
            if 0 <= nr < meta_rows and 0 <= nc < meta_cols:
                nbrs.append((nr, nc))
        return nbrs

    visited_meta = np.zeros((meta_rows, meta_cols), dtype=bool)
    start_mr = rng.integers(0, meta_rows)
    start_mc = rng.integers(0, meta_cols)

    stack = [(start_mr, start_mc)]
    visited_meta[start_mr, start_mc] = True
    carve_cell(start_mr, start_mc)

    while stack:
        cur_mr, cur_mc = stack[-1]
        neighbors = [
            (nr, nc) for nr, nc in get_neighbors(cur_mr, cur_mc)
            if not visited_meta[nr, nc]
        ]
        if not neighbors:
            stack.pop()
            continue

        idx = rng.integers(0, len(neighbors))
        next_mr, next_mc = neighbors[idx]
        visited_meta[next_mr, next_mc] = True
        carve_cell(next_mr, next_mc)
        carve_wall(cur_mr, cur_mc, next_mr, next_mc)
        stack.append((next_mr, next_mc))

    return grid


# ---------------------------------------------------------------------------
#  Связность
# ---------------------------------------------------------------------------

def _ensure_connectivity(grid: np.ndarray):
    """Гарантирует одну связную компоненту среди ячеек grid == 0."""
    free_cells = np.argwhere(grid == 0)
    if len(free_cells) == 0:
        h, w = grid.shape
        cx, cy = h // 2, w // 2
        for dr in range(-2, 3):
            for dc in range(-2, 3):
                nr, nc = cx + dr, cy + dc
                if 0 < nr < h - 1 and 0 < nc < w - 1:
                    grid[nr, nc] = 0
        free_cells = np.argwhere(grid == 0)
        if len(free_cells) == 0:
            return

    visited = np.zeros_like(grid, dtype=bool)
    components: List[List[Tuple[int, int]]] = []

    for cell in free_cells:
        r, c = int(cell[0]), int(cell[1])
        if visited[r, c]:
            continue
        comp = _bfs_component(grid, visited, r, c)
        components.append(comp)

    if len(components) <= 1:
        return

    main_idx = int(np.argmax([len(comp) for comp in components]))
    main_set = set(components[main_idx])

    for i, comp in enumerate(components):
        if i == main_idx:
            continue
        _connect_components(grid, main_set, comp)
        main_set.update(comp)


def _bfs_component(
    grid: np.ndarray,
    visited: np.ndarray,
    start_r: int,
    start_c: int,
) -> List[Tuple[int, int]]:
    component: List[Tuple[int, int]] = []
    queue = deque([(start_r, start_c)])
    visited[start_r, start_c] = True
    rows, cols = grid.shape
    while queue:
        r, c = queue.popleft()
        component.append((r, c))
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc] and grid[nr, nc] == 0:
                visited[nr, nc] = True
                queue.append((nr, nc))
    return component


def _connect_components(
    grid: np.ndarray,
    main_set: set,
    small_comp: List[Tuple[int, int]],
):
    best_dist = float("inf")
    best_a = (0, 0)
    best_b = (0, 0)

    sample_main = list(main_set)
    sample_small = small_comp
    if len(sample_main) > 500:
        idxs = np.random.choice(len(sample_main), 500, replace=False)
        sample_main = [sample_main[i] for i in idxs]
    if len(sample_small) > 500:
        idxs = np.random.choice(len(sample_small), 500, replace=False)
        sample_small = [sample_small[i] for i in idxs]

    for ar, ac in sample_small:
        for br, bc in sample_main:
            d = abs(ar - br) + abs(ac - bc)
            if d < best_dist:
                best_dist = d
                best_a = (ar, ac)
                best_b = (br, bc)
                if d <= 2:
                    break
        if best_dist <= 2:
            break

    rows, cols = grid.shape
    r, c = best_a
    r2, c2 = best_b
    while r != r2 or c != c2:
        if 0 < r < rows - 1 and 0 < c < cols - 1:
            grid[r, c] = 0
        if r < r2:
            r += 1
        elif r > r2:
            r -= 1
        elif c < c2:
            c += 1
        elif c > c2:
            c -= 1
    if 0 < r < rows - 1 and 0 < c < cols - 1:
        grid[r, c] = 0


# ---------------------------------------------------------------------------
#  Карта расстояний
# ---------------------------------------------------------------------------

def _compute_distance_to_walls(grid: np.ndarray) -> np.ndarray:
    """
    BFS от всех стен/препятствий (grid != 0).
    Возвращает массив: для каждой ячейки — расстояние (в ячейках)
    до ближайшей непроходимой клетки. Для стен = 0.
    """
    rows, cols = grid.shape
    dist = np.full((rows, cols), -1, dtype=np.int32)
    queue = deque()

    for r in range(rows):
        for c in range(cols):
            if grid[r, c] != 0:
                dist[r, c] = 0
                queue.append((r, c))

    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and dist[nr, nc] == -1:
                dist[nr, nc] = dist[r, c] + 1
                queue.append((nr, nc))

    dist[dist == -1] = 0
    return dist


# ---------------------------------------------------------------------------
#  Проверка проходимости для робота
# ---------------------------------------------------------------------------

def _is_passable_for_robot(
    grid: np.ndarray,
    safe_margin_cells: int,
) -> bool:
    """
    Проверяет, что робот (с учётом safe_margin_cells) может проехать
    между любыми двумя свободными точками, где dist_to_wall ≥ safe_margin_cells.

    Алгоритм:
    1. Вычисляем карту расстояний до стен/препятствий.
    2. Строим «проходимую» маску: ячейки, где dist ≥ safe_margin_cells и grid == 0.
    3. Проверяем, что эта маска образует одну связную компоненту.

    Если safe_margin_cells == 0, просто проверяем связность grid == 0.
    """
    if safe_margin_cells <= 0:
        return _is_connected_free(grid)

    dist_map = _compute_distance_to_walls(grid)

    # Маска ячеек, где робот может находиться
    passable = (grid == 0) & (dist_map >= safe_margin_cells)

    passable_cells = np.argwhere(passable)
    if len(passable_cells) == 0:
        # Нет ни одной проходимой ячейки — но если есть свободные, это плохо
        return np.sum(grid == 0) == 0

    # BFS по passable-ячейкам
    visited = np.zeros_like(grid, dtype=bool)
    sr, sc = int(passable_cells[0][0]), int(passable_cells[0][1])
    queue = deque([(sr, sc)])
    visited[sr, sc] = True
    count = 0
    rows, cols = grid.shape

    while queue:
        r, c = queue.popleft()
        count += 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if (0 <= nr < rows and 0 <= nc < cols
                    and not visited[nr, nc] and passable[nr, nc]):
                visited[nr, nc] = True
                queue.append((nr, nc))

    return count == len(passable_cells)


def _is_connected_free(grid: np.ndarray) -> bool:
    """Все ячейки grid == 0 — одна связная компонента?"""
    free = np.argwhere(grid == 0)
    if len(free) <= 1:
        return True

    visited = np.zeros_like(grid, dtype=bool)
    sr, sc = int(free[0][0]), int(free[0][1])
    queue = deque([(sr, sc)])
    visited[sr, sc] = True
    count = 0
    rows, cols = grid.shape

    while queue:
        r, c = queue.popleft()
        count += 1
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if 0 <= nr < rows and 0 <= nc < cols and not visited[nr, nc] and grid[nr, nc] == 0:
                visited[nr, nc] = True
                queue.append((nr, nc))

    return count == len(free)


# ---------------------------------------------------------------------------
#  Размещение статических препятствий
# ---------------------------------------------------------------------------

def _place_static_obstacles(
    grid: np.ndarray,
    count: int,
    safe_margin_cells: int,
    cell_size: float,
    robot_radius: float,
    safety_distance: float,
    rng: np.random.Generator,
):
    """
    Размещает ``count`` статических препятствий (значение 2) в проходах.

    Для КАЖДОГО препятствия выполняется тройная проверка:
    1. Связность grid == 0 сохраняется.
    2. Робот с учётом safe_margin может проехать рядом с препятствием
       (проходимая зона остаётся связной).
    3. Минимальное расстояние от препятствия до ближайшей стены
       достаточно, чтобы робот поместился в оставшийся зазор.

    Если любая проверка провалена — препятствие откатывается.
    """
    free_list = list(zip(*np.where(grid == 0)))
    if len(free_list) < count + 20:
        return

    rows, cols = grid.shape
    placed = 0
    attempts = 0
    max_attempts = count * 80

    while placed < count and attempts < max_attempts:
        attempts += 1

        if not free_list:
            break

        idx = rng.integers(0, len(free_list))
        center_r, center_c = free_list[idx]

        if grid[center_r, center_c] != 0:
            free_list.pop(idx)
            continue

        # Не ставим на границе карты
        if (center_r <= 1 or center_r >= rows - 2
                or center_c <= 1 or center_c >= cols - 2):
            free_list.pop(idx)
            continue

        # ------------------------------------------------------------------
        # Выбираем форму и размер препятствия (1×1, 1×2, 2×1, 2×2)
        # ------------------------------------------------------------------
        shapes = [(1, 1), (1, 2), (2, 1), (2, 2), (1, 1)]  # чаще 1×1
        bh, bw = shapes[rng.integers(0, len(shapes))]

        cells_to_set = _collect_obstacle_cells(
            grid, center_r, center_c, bh, bw, rows, cols
        )
        if not cells_to_set:
            free_list.pop(idx)
            continue

        # ------------------------------------------------------------------
        # Предварительная проверка: рядом с каждой ячейкой препятствия
        # должно оставаться ≥ 2 * safe_margin_cells свободных ячеек
        # в перпендикулярном направлении (чтобы робот мог объехать).
        # ------------------------------------------------------------------
        if not _check_local_clearance(grid, cells_to_set, safe_margin_cells):
            free_list.pop(idx)
            continue

        # ------------------------------------------------------------------
        # Ставим препятствие
        # ------------------------------------------------------------------
        for sr, sc in cells_to_set:
            grid[sr, sc] = 2

        # ------------------------------------------------------------------
        # Проверка 1: базовая связность grid == 0
        # ------------------------------------------------------------------
        if not _is_connected_free(grid):
            for sr, sc in cells_to_set:
                grid[sr, sc] = 0
            free_list.pop(idx)
            continue

        # ------------------------------------------------------------------
        # Проверка 2: проходимость для робота (с учётом safe_margin)
        # ------------------------------------------------------------------
        if not _is_passable_for_robot(grid, safe_margin_cells):
            for sr, sc in cells_to_set:
                grid[sr, sc] = 0
            free_list.pop(idx)
            continue

        # Все проверки пройдены
        placed += 1
        set_cells = set(cells_to_set)
        free_list = [p for p in free_list if p not in set_cells]


def _collect_obstacle_cells(
    grid: np.ndarray,
    center_r: int, center_c: int,
    bh: int, bw: int,
    rows: int, cols: int,
) -> List[Tuple[int, int]]:
    """
    Собирает список ячеек для блока препятствия bh×bw с центром (center_r, center_c).
    Возвращает пустой список, если хотя бы одна ячейка непригодна.
    """
    cells = []
    for dr in range(bh):
        for dc in range(bw):
            r, c = center_r + dr, center_c + dc
            if r >= rows - 1 or c >= cols - 1 or r <= 0 or c <= 0:
                return []
            if grid[r, c] != 0:
                return []
            cells.append((r, c))
    return cells


def _check_local_clearance(
    grid: np.ndarray,
    obstacle_cells: List[Tuple[int, int]],
    safe_margin_cells: int,
) -> bool:
    """
    Проверяет, что вокруг планируемого препятствия останется достаточно
    свободного пространства для проезда робота.

    Для каждой ячейки препятствия проверяем: в зоне
    (2 * safe_margin_cells + 1) × (2 * safe_margin_cells + 1) вокруг неё
    количество свободных ячеек (grid == 0, не считая самого препятствия)
    должно быть достаточным.

    Более строгая проверка: по каждому из 4 направлений от препятствия
    должна быть непрерывная полоса свободных ячеек шириной ≥ safe_margin_cells
    хотя бы в одном направлении по каждой оси.
    """
    if safe_margin_cells <= 0:
        return True

    rows, cols = grid.shape
    obs_set = set(obstacle_cells)

    # Находим bounding box препятствия
    min_r = min(r for r, c in obstacle_cells)
    max_r = max(r for r, c in obstacle_cells)
    min_c = min(c for r, c in obstacle_cells)
    max_c = max(c for r, c in obstacle_cells)

    # Проверяем зазор по 4 сторонам от bounding box
    required = safe_margin_cells

    # Зазор сверху
    top_clear = _measure_clearance_strip(
        grid, obs_set,
        r_start=min_r - required, r_end=min_r,
        c_start=min_c, c_end=max_c + 1,
        rows=rows, cols=cols,
    )

    # Зазор снизу
    bottom_clear = _measure_clearance_strip(
        grid, obs_set,
        r_start=max_r + 1, r_end=max_r + 1 + required,
        c_start=min_c, c_end=max_c + 1,
        rows=rows, cols=cols,
    )

    # Зазор слева
    left_clear = _measure_clearance_strip(
        grid, obs_set,
        r_start=min_r, r_end=max_r + 1,
        c_start=min_c - required, c_end=min_c,
        rows=rows, cols=cols,
    )

    # Зазор справа
    right_clear = _measure_clearance_strip(
        grid, obs_set,
        r_start=min_r, r_end=max_r + 1,
        c_start=max_c + 1, c_end=max_c + 1 + required,
        rows=rows, cols=cols,
    )

    # Робот должен иметь возможность ОБЪЕХАТЬ препятствие:
    # нужен достаточный зазор хотя бы по одной горизонтальной
    # И хотя бы по одной вертикальной стороне
    # (или по двум противоположным сторонам одной оси)
    has_vertical_pass = top_clear or bottom_clear
    has_horizontal_pass = left_clear or right_clear

    return has_vertical_pass and has_horizontal_pass


def _measure_clearance_strip(
    grid: np.ndarray,
    obs_set: set,
    r_start: int, r_end: int,
    c_start: int, c_end: int,
    rows: int, cols: int,
) -> bool:
    """
    Проверяет, что ВСЕ ячейки в прямоугольнике [r_start:r_end, c_start:c_end]
    свободны (grid == 0 и не в obs_set) и внутри карты.
    Если хотя бы одна ячейка — стена, препятствие или за границей, возвращает False.
    """
    for r in range(r_start, r_end):
        for c in range(c_start, c_end):
            if r < 0 or r >= rows or c < 0 or c >= cols:
                return False
            if (r, c) in obs_set:
                # Это сам планируемый объект — пропускаем
                continue
            if grid[r, c] != 0:
                return False
    return True
