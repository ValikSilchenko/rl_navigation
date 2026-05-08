"""
Генерация лабиринта с гарантированным путём между любыми двумя свободными точками.

Проходы масштабируются относительно размера робота:
  - Ширина основных коридоров = robot_passage_cells * коэффициент (3–5x)
  - В коридорах размещаются препятствия двух типов:
      A) Частично перекрывающие — робот может протиснуться (зазор ≥ robot + 15-20%)
      B) Полностью перекрывающие — робот обязан искать обходной путь

Связность свободных ячеек (grid == 0) гарантируется после каждой модификации.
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
    wall_density: float = 0.3,
    num_static_obstacles: int = 10,
    min_passage_width: int = 2,
    rng: Optional[np.random.Generator] = None,
) -> np.ndarray:
    """
    Генерирует 2-D сетку лабиринта.

    Значения ячеек:
        0 — свободно
        1 — стена (граница / перегородка лабиринта)
        2 — статическое препятствие в проходе

    Гарантии:
        • Все ячейки со значением 0 образуют одну связную компоненту.
        • Робот (окружность радиуса robot_radius) может проехать по любому
          маршруту, соединяющему две свободные точки, за исключением проходов,
          заблокированных препятствиями типа «полная блокировка».
          Для таких проходов всегда существует альтернативный обход.

    Args:
        grid_size:     размер сетки N×N
        cell_size:     метрический размер одной ячейки (м)
        robot_radius:  радиус робота (м)
        wall_density:  не используется напрямую, сохранён для совместимости
        num_static_obstacles: сколько препятствий разместить в проходах
        min_passage_width:    минимальная ширина прохода в ячейках (переопределяется,
                              если робот не влезает)
        rng:           numpy random generator
    """
    if rng is None:
        rng = np.random.default_rng()

    # ------------------------------------------------------------------
    # 1. Рассчитываем минимальную ширину прохода в ячейках
    #    robot_diameter + зазор 20 % ≤ passage_width * cell_size
    # ------------------------------------------------------------------
    robot_diameter = 2.0 * robot_radius
    clearance_factor = 1.20                       # 20 % запас
    min_passage_m = robot_diameter * clearance_factor
    robot_passage_cells = max(
        min_passage_width,
        int(math.ceil(min_passage_m / cell_size)),
    )
    # Основные коридоры в 3-5 раз шире робота
    corridor_width = max(
        robot_passage_cells * 3,
        min_passage_width * 3,
    )
    # Ограничиваем, чтобы лабиринт вообще поместился
    corridor_width = min(corridor_width, grid_size // 4)
    corridor_width = max(corridor_width, 3)

    # ------------------------------------------------------------------
    # 2. Строим «толстый» лабиринт рекурсивным делением
    # ------------------------------------------------------------------
    grid = np.zeros((grid_size, grid_size), dtype=np.int32)

    # Границы
    grid[0, :] = 1
    grid[-1, :] = 1
    grid[:, 0] = 1
    grid[:, -1] = 1

    _recursive_division(
        grid,
        x_start=1, y_start=1,
        width=grid_size - 2, height=grid_size - 2,
        corridor_width=corridor_width,
        passage_cells=robot_passage_cells,
        rng=rng,
    )

    # ------------------------------------------------------------------
    # 3. Гарантируем связность (убираем лишние стены при необходимости)
    # ------------------------------------------------------------------
    _ensure_connectivity(grid)

    # ------------------------------------------------------------------
    # 4. Размещаем статические препятствия в проходах
    #    ~60 % частично перекрывающих, ~40 % полностью перекрывающих
    # ------------------------------------------------------------------
    n_partial = max(1, int(num_static_obstacles * 0.6))
    n_full = num_static_obstacles - n_partial

    _place_partial_obstacles(grid, n_partial, robot_passage_cells, rng)
    _place_full_obstacles(grid, n_full, robot_passage_cells, rng)

    # Финальная проверка связности (grid == 0)
    _ensure_connectivity(grid)

    return grid


def find_free_positions(
    grid: np.ndarray,
    num_positions: Optional[int] = None,
    min_distance: int = 5,
    rng: Optional[np.random.Generator] = None,
) -> List[Tuple[int, int]]:
    """
    Выбирает ``num_positions`` свободных ячеек (grid == 0),
    расположенных на манхэттенском расстоянии ≥ ``min_distance``.
    """
    if rng is None:
        rng = np.random.default_rng()

    free_cells = list(zip(*np.where(grid == 0)))
    if num_positions is None:
        num_positions = len(free_cells)

    if len(free_cells) < num_positions:
        raise ValueError(
            f"Need {num_positions} free cells, but only {len(free_cells)} available"
        )

    indices = np.arange(len(free_cells))
    rng.shuffle(indices)

    positions: List[Tuple[int, int]] = []

    # Первый проход — с полным ограничением расстояния
    for idx in indices:
        r, c = free_cells[idx]
        if all(abs(r - pr) + abs(c - pc) >= min_distance for pr, pc in positions):
            positions.append((r, c))
        if len(positions) >= num_positions:
            return positions

    # Если не хватило — снижаем требования по расстоянию итеративно
    for relaxed in range(min_distance - 1, 0, -1):
        rng.shuffle(indices)
        for idx in indices:
            r, c = free_cells[idx]
            if (r, c) in positions:
                continue
            if all(abs(r - pr) + abs(c - pc) >= relaxed for pr, pc in positions):
                positions.append((r, c))
            if len(positions) >= num_positions:
                return positions

    # Крайний случай — берём любые свободные ячейки
    for idx in indices:
        r, c = free_cells[idx]
        if (r, c) not in positions:
            positions.append((r, c))
        if len(positions) >= num_positions:
            break

    return positions[:num_positions]


# ---------------------------------------------------------------------------
#  Рекурсивное деление с «толстыми» коридорами
# ---------------------------------------------------------------------------

def _recursive_division(
    grid: np.ndarray,
    x_start: int,
    y_start: int,
    width: int,
    height: int,
    corridor_width: int,
    passage_cells: int,
    rng: np.random.Generator,
):
    """
    Рекурсивно делит прямоугольную область стенами, оставляя проход
    шириной не менее ``passage_cells`` ячеек.

    ``corridor_width`` определяет минимальный размер подобласти, при котором
    деление ещё имеет смысл (создаёт широкие коридоры).
    """
    min_room = corridor_width + passage_cells + 1

    if width < min_room or height < min_room:
        return

    # Выбор направления деления
    if width > height * 1.3:
        horizontal = False
    elif height > width * 1.3:
        horizontal = True
    else:
        horizontal = rng.random() < 0.5

    if horizontal:
        _divide_horizontal(
            grid, x_start, y_start, width, height,
            corridor_width, passage_cells, rng,
        )
    else:
        _divide_vertical(
            grid, x_start, y_start, width, height,
            corridor_width, passage_cells, rng,
        )


def _divide_horizontal(
    grid: np.ndarray,
    x_start: int, y_start: int,
    width: int, height: int,
    corridor_width: int,
    passage_cells: int,
    rng: np.random.Generator,
):
    """Горизонтальное деление: ставим стену по строке, оставляем широкий проход."""
    margin = corridor_width
    if height < 2 * margin + 1:
        return

    lo = y_start + margin
    hi = y_start + height - margin
    if lo >= hi:
        return
    wall_y = int(rng.integers(lo, hi))

    # Выбираем место прохода (непрерывный отрезок шириной passage_cells)
    max_start = x_start + width - passage_cells
    if max_start <= x_start:
        passage_start = x_start
    else:
        passage_start = int(rng.integers(x_start, max_start))
    passage_end = passage_start + passage_cells

    # Ставим стену
    for x in range(x_start, x_start + width):
        if not (passage_start <= x < passage_end):
            grid[wall_y, x] = 1

    # Дополнительный проход (создаёт петлю / тупик — 30 % шанс)
    if width > passage_cells * 3 and rng.random() < 0.30:
        extra_start = int(rng.integers(x_start, max(x_start + 1, max_start)))
        for x in range(extra_start, min(extra_start + passage_cells, x_start + width)):
            grid[wall_y, x] = 0

    # Рекурсия
    top_h = wall_y - y_start
    bot_h = y_start + height - wall_y - 1

    _recursive_division(
        grid, x_start, y_start, width, top_h,
        corridor_width, passage_cells, rng,
    )
    _recursive_division(
        grid, x_start, wall_y + 1, width, bot_h,
        corridor_width, passage_cells, rng,
    )


def _divide_vertical(
    grid: np.ndarray,
    x_start: int, y_start: int,
    width: int, height: int,
    corridor_width: int,
    passage_cells: int,
    rng: np.random.Generator,
):
    """Вертикальное деление: ставим стену по столбцу, оставляем широкий проход."""
    margin = corridor_width
    if width < 2 * margin + 1:
        return

    lo = x_start + margin
    hi = x_start + width - margin
    if lo >= hi:
        return
    wall_x = int(rng.integers(lo, hi))

    max_start = y_start + height - passage_cells
    if max_start <= y_start:
        passage_start = y_start
    else:
        passage_start = int(rng.integers(y_start, max_start))
    passage_end = passage_start + passage_cells

    for y in range(y_start, y_start + height):
        if not (passage_start <= y < passage_end):
            grid[y, wall_x] = 1

    if height > passage_cells * 3 and rng.random() < 0.30:
        extra_start = int(rng.integers(y_start, max(y_start + 1, max_start)))
        for y in range(extra_start, min(extra_start + passage_cells, y_start + height)):
            grid[extra_start, wall_x] = 0

    left_w = wall_x - x_start
    right_w = x_start + width - wall_x - 1

    _recursive_division(
        grid, x_start, y_start, left_w, height,
        corridor_width, passage_cells, rng,
    )
    _recursive_division(
        grid, wall_x + 1, y_start, right_w, height,
        corridor_width, passage_cells, rng,
    )


# ---------------------------------------------------------------------------
#  Связность
# ---------------------------------------------------------------------------

def _ensure_connectivity(grid: np.ndarray):
    """
    Проверяет, что все ячейки с grid == 0 образуют одну компоненту связности.
    Если нет — соединяет компоненты, убирая стены по кратчайшему пути.
    """
    free_cells = np.argwhere(grid == 0)
    if len(free_cells) == 0:
        # Аварийная расчистка центра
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

    # BFS — находим компоненты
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

    # Сливаем все компоненты с главной (наибольшей)
    main_idx = int(np.argmax([len(c) for c in components]))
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
    """BFS по ячейкам grid == 0, помечает visited, возвращает список ячеек."""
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
    """
    Прокладывает коридор (убирает стены) между ближайшими ячейками
    основной компоненты и маленькой.
    """
    best_dist = float("inf")
    best_a: Tuple[int, int] = (0, 0)
    best_b: Tuple[int, int] = (0, 0)

    # Ограничиваем перебор для больших множеств
    sample_main = list(main_set)
    sample_small = small_comp
    if len(sample_main) > 300:
        idxs = np.random.choice(len(sample_main), 300, replace=False)
        sample_main = [sample_main[i] for i in idxs]
    if len(sample_small) > 300:
        idxs = np.random.choice(len(sample_small), 300, replace=False)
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

    # Прокладываем L-образный путь
    r1, c1 = best_a
    r2, c2 = best_b
    cr, cc = r1, c1
    rows, cols = grid.shape

    while cr != r2 or cc != c2:
        if 0 < cr < rows - 1 and 0 < cc < cols - 1:
            if grid[cr, cc] != 0:
                grid[cr, cc] = 0
        # Двигаемся: сначала по строке, потом по столбцу
        if cr < r2:
            cr += 1
        elif cr > r2:
            cr -= 1
        elif cc < c2:
            cc += 1
        elif cc > c2:
            cc -= 1

    if 0 < cr < rows - 1 and 0 < cc < cols - 1:
        grid[cr, cc] = 0


# ---------------------------------------------------------------------------
#  Препятствия в проходах
# ---------------------------------------------------------------------------

def _find_corridors(
    grid: np.ndarray,
    min_width: int,
) -> List[dict]:
    """
    Ищет горизонтальные и вертикальные «коридоры» — непрерывные полосы
    свободных ячеек шириной ≥ min_width, ограниченные стенами с двух сторон.

    Возвращает список словарей:
        {
            "orientation": "h" | "v",
            "row" / "col": int,     — фиксированная координата
            "start": int,           — начало коридора
            "end": int,             — конец (не включая)
            "width": int,           — ширина свободного пространства
        }
    """
    rows, cols = grid.shape
    corridors = []

    # Горизонтальные коридоры (вдоль столбцов)
    for r in range(1, rows - 1):
        c = 1
        while c < cols - 1:
            if grid[r, c] == 0:
                # Нашли начало свободного отрезка
                start = c
                while c < cols - 1 and grid[r, c] == 0:
                    c += 1
                end = c
                length = end - start
                if length >= min_width:
                    # Оцениваем «ширину» коридора (вверх-вниз)
                    w = _measure_width_vertical(grid, r, start, end)
                    corridors.append({
                        "orientation": "h",
                        "row": r,
                        "start": start,
                        "end": end,
                        "width": w,
                    })
            else:
                c += 1

    # Вертикальные коридоры (вдоль строк)
    for c in range(1, cols - 1):
        r = 1
        while r < rows - 1:
            if grid[r, c] == 0:
                start = r
                while r < rows - 1 and grid[r, c] == 0:
                    r += 1
                end = r
                length = end - start
                if length >= min_width:
                    w = _measure_width_horizontal(grid, c, start, end)
                    corridors.append({
                        "orientation": "v",
                        "col": c,
                        "start": start,
                        "end": end,
                        "width": w,
                    })
            else:
                r += 1

    return corridors


def _measure_width_vertical(
    grid: np.ndarray, row: int, col_start: int, col_end: int
) -> int:
    """Измеряет вертикальную ширину коридора (сколько свободных строк
    подряд над и под ``row`` в диапазоне столбцов)."""
    rows = grid.shape[0]
    up = 0
    for dr in range(1, rows):
        r = row - dr
        if r < 0:
            break
        if all(grid[r, c] == 0 for c in range(col_start, col_end)):
            up += 1
        else:
            break
    down = 0
    for dr in range(1, rows):
        r = row + dr
        if r >= rows:
            break
        if all(grid[r, c] == 0 for c in range(col_start, col_end)):
            down += 1
        else:
            break
    return 1 + up + down


def _measure_width_horizontal(
    grid: np.ndarray, col: int, row_start: int, row_end: int
) -> int:
    """Аналогично, но горизонтальная ширина."""
    cols = grid.shape[1]
    left = 0
    for dc in range(1, cols):
        c = col - dc
        if c < 0:
            break
        if all(grid[r, c] == 0 for r in range(row_start, row_end)):
            left += 1
        else:
            break
    right = 0
    for dc in range(1, cols):
        c = col + dc
        if c >= cols:
            break
        if all(grid[r, c] == 0 for r in range(row_start, row_end)):
            right += 1
        else:
            break
    return 1 + left + right


# ---- Частичные препятствия ------------------------------------------------

def _place_partial_obstacles(
    grid: np.ndarray,
    count: int,
    robot_passage_cells: int,
    rng: np.random.Generator,
):
    """
    Размещает препятствия, которые **частично** перекрывают проход.
    Оставляет зазор ≥ robot_passage_cells ячеек, чтобы робот мог проехать.

    Препятствие — прямоугольный блок значения 2, прилегающий к одной из стен
    коридора и оставляющий достаточный просвет с противоположной стороны.
    """
    corridors = _find_corridors(grid, min_width=robot_passage_cells + 2)
    if not corridors:
        return

    rng.shuffle(corridors)
    placed = 0
    attempts = 0
    max_attempts = count * 30

    while placed < count and attempts < max_attempts:
        attempts += 1
        cor = corridors[rng.integers(0, len(corridors))]

        if cor["orientation"] == "h":
            ok = _try_place_partial_h(grid, cor, robot_passage_cells, rng)
        else:
            ok = _try_place_partial_v(grid, cor, robot_passage_cells, rng)

        if ok:
            placed += 1


def _try_place_partial_h(
    grid: np.ndarray,
    corridor: dict,
    robot_cells: int,
    rng: np.random.Generator,
) -> bool:
    """Пытается разместить частичное препятствие в горизонтальном коридоре."""
    row = corridor["row"]
    start = corridor["start"]
    end = corridor["end"]
    width = corridor["width"]
    rows, cols = grid.shape

    # Ширина препятствия (по горизонтали, т.е. по столбцам)
    obs_len = rng.integers(1, max(2, min(4, end - start - robot_cells)))
    # Позиция по горизонтали
    max_pos = end - obs_len
    if max_pos <= start:
        return False
    obs_col = int(rng.integers(start, max_pos))

    # Высота препятствия (по вертикали) — не более width - robot_cells
    max_obs_h = max(1, width - robot_cells)
    obs_h = rng.integers(1, max(2, max_obs_h + 1))

    # Прилепляем к верхней или нижней стене коридора
    if rng.random() < 0.5:
        # К верху — ищем верхнюю стену
        obs_row = row
        for dr in range(1, rows):
            if row - dr < 0 or grid[row - dr, obs_col] != 0:
                obs_row = row - dr + 1
                break
    else:
        # К низу
        obs_row = row
        for dr in range(1, rows):
            if row + dr >= rows or grid[row + dr, obs_col] != 0:
                obs_row = row + dr - obs_h
                break

    if obs_row < 1 or obs_row + obs_h >= rows - 1:
        return False

    # Проверяем, что не перекроем проход полностью
    cells_to_set = []
    for dr in range(obs_h):
        for dc in range(obs_len):
            r, c = obs_row + dr, obs_col + dc
            if r <= 0 or r >= rows - 1 or c <= 0 or c >= cols - 1:
                return False
            if grid[r, c] != 0:
                return False
            cells_to_set.append((r, c))

    # Временно ставим
    for r, c in cells_to_set:
        grid[r, c] = 2

    # Проверяем связность
    if _is_connected_free(grid):
        return True
    else:
        # Откат
        for r, c in cells_to_set:
            grid[r, c] = 0
        return False


def _try_place_partial_v(
    grid: np.ndarray,
    corridor: dict,
    robot_cells: int,
    rng: np.random.Generator,
) -> bool:
    """Пытается разместить частичное препятствие в вертикальном коридоре."""
    col = corridor["col"]
    start = corridor["start"]
    end = corridor["end"]
    width = corridor["width"]
    rows, cols = grid.shape

    obs_len = rng.integers(1, max(2, min(4, end - start - robot_cells)))
    max_pos = end - obs_len
    if max_pos <= start:
        return False
    obs_row = int(rng.integers(start, max_pos))

    max_obs_w = max(1, width - robot_cells)
    obs_w = rng.integers(1, max(2, max_obs_w + 1))

    if rng.random() < 0.5:
        obs_col = col
        for dc in range(1, cols):
            if col - dc < 0 or grid[obs_row, col - dc] != 0:
                obs_col = col - dc + 1
                break
    else:
        obs_col = col
        for dc in range(1, cols):
            if col + dc >= cols or grid[obs_row, col + dc] != 0:
                obs_col = col + dc - obs_w
                break

    if obs_col < 1 or obs_col + obs_w >= cols - 1:
        return False

    cells_to_set = []
    for dr in range(obs_len):
        for dc in range(obs_w):
            r, c = obs_row + dr, obs_col + dc
            if r <= 0 or r >= rows - 1 or c <= 0 or c >= cols - 1:
                return False
            if grid[r, c] != 0:
                return False
            cells_to_set.append((r, c))

    for r, c in cells_to_set:
        grid[r, c] = 2

    if _is_connected_free(grid):
        return True
    else:
        for r, c in cells_to_set:
            grid[r, c] = 0
        return False


# ---- Полностью перекрывающие препятствия ----------------------------------

def _place_full_obstacles(
    grid: np.ndarray,
    count: int,
    robot_passage_cells: int,
    rng: np.random.Generator,
):
    """
    Размещает препятствия, **полностью** перекрывающие проход для робота.
    Робот (размер robot_passage_cells) НЕ сможет пройти напрямую
    и будет вынужден искать обходной путь.

    Связность grid == 0 сохраняется (всегда есть обход).
    """
    corridors = _find_corridors(grid, min_width=robot_passage_cells)
    if not corridors:
        return

    # Фильтруем: ширина коридора должна быть близка к минимальной
    # (чтобы полная блокировка имела смысл)
    narrow = [c for c in corridors if c["width"] <= robot_passage_cells * 3]
    if not narrow:
        narrow = corridors

    rng.shuffle(narrow)
    placed = 0
    attempts = 0
    max_attempts = count * 40

    while placed < count and attempts < max_attempts:
        attempts += 1
        cor = narrow[rng.integers(0, len(narrow))]

        if cor["orientation"] == "h":
            ok = _try_place_full_h(grid, cor, robot_passage_cells, rng)
        else:
            ok = _try_place_full_v(grid, cor, robot_passage_cells, rng)

        if ok:
            placed += 1


def _try_place_full_h(
    grid: np.ndarray,
    corridor: dict,
    robot_cells: int,
    rng: np.random.Generator,
) -> bool:
    """Полная блокировка горизонтального коридора."""
    row = corridor["row"]
    start = corridor["start"]
    end = corridor["end"]
    width = corridor["width"]
    rows, cols = grid.shape

    # Столбец, в котором ставим блокирующий столб
    obs_col = int(rng.integers(start + 1, max(start + 2, end - 1)))

    # Высота = вся ширина коридора (перекрываем полностью)
    half_w = width // 2

    cells_to_set = []
    for dr in range(-half_w, half_w + 1):
        r = row + dr
        if 0 < r < rows - 1 and grid[r, obs_col] == 0:
            cells_to_set.append((r, obs_col))

    # Оставляем щель МЕНЬШЕ robot_cells с одной стороны
    # (робот не пролезет, но визуально видно, что это узкий проход)
    gap = max(0, robot_cells - 2)  # Зазор < robot_cells => непроходимо
    if gap > 0 and len(cells_to_set) > gap:
        if rng.random() < 0.5:
            cells_to_set = cells_to_set[gap:]  # Убираем сверху
        else:
            cells_to_set = cells_to_set[:-gap]  # Убираем снизу

    if not cells_to_set:
        return False

    # Ставим
    for r, c in cells_to_set:
        grid[r, c] = 2

    # Проверяем связность (обходной путь должен существовать)
    if _is_connected_free(grid):
        return True
    else:
        for r, c in cells_to_set:
            grid[r, c] = 0
        return False


def _try_place_full_v(
    grid: np.ndarray,
    corridor: dict,
    robot_cells: int,
    rng: np.random.Generator,
) -> bool:
    """Полная блокировка вертикального коридора."""
    col = corridor["col"]
    start = corridor["start"]
    end = corridor["end"]
    width = corridor["width"]
    rows, cols = grid.shape

    obs_row = int(rng.integers(start + 1, max(start + 2, end - 1)))

    half_w = width // 2

    cells_to_set = []
    for dc in range(-half_w, half_w + 1):
        c = col + dc
        if 0 < c < cols - 1 and grid[obs_row, c] == 0:
            cells_to_set.append((obs_row, c))

    gap = max(0, robot_cells - 2)
    if gap > 0 and len(cells_to_set) > gap:
        if rng.random() < 0.5:
            cells_to_set = cells_to_set[gap:]
        else:
            cells_to_set = cells_to_set[:-gap]

    if not cells_to_set:
        return False

    for r, c in cells_to_set:
        grid[r, c] = 2

    if _is_connected_free(grid):
        return True
    else:
        for r, c in cells_to_set:
            grid[r, c] = 0
        return False


# ---------------------------------------------------------------------------
#  Утилиты
# ---------------------------------------------------------------------------

def _is_connected_free(grid: np.ndarray) -> bool:
    """Проверяет, что все ячейки grid == 0 образуют одну связную компоненту."""
    free = np.argwhere(grid == 0)
    if len(free) <= 1:
        return True

    visited = np.zeros_like(grid, dtype=bool)
    start_r, start_c = int(free[0][0]), int(free[0][1])
    queue = deque([(start_r, start_c)])
    visited[start_r, start_c] = True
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
