import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


OUT_DIR = Path(__file__).resolve().parent
BLUE = "#31688e"
ORANGE = "#b15d2a"
GREEN = "#2f7d4f"
PURPLE = "#6f5aa8"
GRAY = "#555555"


def load_font(size: int, *, bold: bool = False):
    candidates = (
        ["arialbd.ttf", "DejaVuSans-Bold.ttf", "C:/Windows/Fonts/arialbd.ttf"]
        if bold
        else ["arial.ttf", "DejaVuSans.ttf", "C:/Windows/Fonts/arial.ttf"]
    )
    for name in candidates:
        try:
            return ImageFont.truetype(name, size=size)
        except OSError:
            continue
    return ImageFont.load_default()


def path_laplacian(n: int) -> np.ndarray:
    lap = np.zeros((n, n), dtype=float)
    for i in range(n):
        if i > 0:
            lap[i, i - 1] = -1.0
            lap[i, i] += 1.0
        if i + 1 < n:
            lap[i, i + 1] = -1.0
            lap[i, i] += 1.0
    return lap


def cycle_laplacian(n: int) -> np.ndarray:
    lap = path_laplacian(n)
    lap[0, -1] = lap[-1, 0] = -1.0
    lap[0, 0] += 1.0
    lap[-1, -1] += 1.0
    return lap


def grid_laplacian(side: int) -> np.ndarray:
    n = side * side
    lap = np.zeros((n, n), dtype=float)
    for r in range(side):
        for c in range(side):
            i = r * side + c
            for rr, cc in [(r - 1, c), (r + 1, c), (r, c - 1), (r, c + 1)]:
                if 0 <= rr < side and 0 <= cc < side:
                    j = rr * side + cc
                    lap[i, j] = -1.0
                    lap[i, i] += 1.0
    return lap


def binary_tree_laplacian(levels: int) -> np.ndarray:
    n = 2**levels - 1
    lap = np.zeros((n, n), dtype=float)
    for i in range(n):
        for child in [2 * i + 1, 2 * i + 2]:
            if child < n:
                lap[i, child] = lap[child, i] = -1.0
                lap[i, i] += 1.0
                lap[child, child] += 1.0
    return lap


def center_out_path_order(n: int) -> list[int]:
    center = (n - 1) // 2
    order = [center]
    for r in range(1, n):
        for idx in [center - r, center + r]:
            if 0 <= idx < n:
                order.append(idx)
        if len(order) == n:
            break
    return order


def center_out_grid_order(side: int) -> list[int]:
    center = (side - 1) / 2.0
    cells = []
    for r in range(side):
        for c in range(side):
            dist = (r - center) ** 2 + (c - center) ** 2
            cells.append((dist, r, c, r * side + c))
    return [idx for _, _, _, idx in sorted(cells)]


def degree_order(lap: np.ndarray, reverse: bool = True) -> list[int]:
    degrees = np.diag(lap)
    return [idx for _, idx in sorted(((float(d), i) for i, d in enumerate(degrees)), reverse=reverse)]


def conditional_matrix(cov: np.ndarray, order: list[int]) -> np.ndarray:
    n = cov.shape[0]
    a_order = np.zeros((n, n), dtype=float)
    for k, idx in enumerate(order):
        if k == 0:
            continue
        prev = order[:k]
        sub = cov[np.ix_(prev, prev)]
        coeff = cov[idx, prev] @ np.linalg.inv(sub)
        a_order[k, :k] = coeff
    return a_order


def triangular_mean_response(cov: np.ndarray, order: list[int], bias_original: np.ndarray) -> np.ndarray:
    a = conditional_matrix(cov, order)
    inv = np.linalg.inv(np.eye(len(order)) - a)
    b_order = bias_original[order]
    m_order = inv @ b_order
    response = np.zeros_like(bias_original)
    for k, idx in enumerate(order):
        response[idx] = m_order[k]
    return response


def amp_for_order(q: np.ndarray, order: list[int]) -> tuple[float, int]:
    cov = np.linalg.inv(q)
    a = conditional_matrix(cov, order)
    inv = np.linalg.inv(np.eye(len(order)) - a)
    return float(np.linalg.norm(inv, ord=2)), int(np.count_nonzero(np.abs(a) > 1e-10))


def q_from_laplacian(lap: np.ndarray, mass: float) -> np.ndarray:
    return mass**2 * np.eye(lap.shape[0]) + lap


def bulk_params(q: np.ndarray) -> tuple[float, float]:
    evals = np.linalg.eigvalsh(q)
    eta = 2.0 / (evals[0] + evals[-1])
    lam = float(np.max(np.abs(1.0 - eta * evals)))
    resolvent = float(1.0 / evals[0])
    return lam, resolvent


def write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    fields: list[str] = []
    for row in rows:
        for key in row:
            if key not in fields:
                fields.append(key)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font, fill="black") -> None:
    box = draw.textbbox((0, 0), text, font=font)
    draw.text((xy[0] - (box[2] - box[0]) / 2, xy[1] - (box[3] - box[1]) / 2), text, font=font, fill=fill)


def line_plot(
    series: dict[str, list[tuple[float, float]]],
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    *,
    log_y: bool = False,
    colors: list[str] | None = None,
) -> None:
    colors = colors or [BLUE, ORANGE, GREEN, PURPLE, GRAY]
    img = Image.new("RGB", (1700, 1040), "white")
    draw = ImageDraw.Draw(img)
    font = load_font(30)
    small_font = load_font(26)
    title_font = load_font(42, bold=True)
    draw_centered(draw, (850, 46), title, title_font)
    x0, y0, x1, y1 = 145, 110, 1605, 870
    draw.rectangle((x0, y0, x1, y1), outline="#dddddd", width=2)
    all_x = [x for pts in series.values() for x, _ in pts]
    all_y = [y for pts in series.values() for _, y in pts]
    if log_y:
        all_y = [math.log10(max(y, 1e-12)) for y in all_y]
    xmin, xmax = min(all_x), max(all_x)
    ymin, ymax = min(all_y), max(all_y)
    if abs(ymax - ymin) < 1e-12:
        ymax += 1.0
        ymin -= 1.0
    for i in range(6):
        frac = i / 5
        x = x0 + frac * (x1 - x0)
        y = y1 - frac * (y1 - y0)
        draw.line((x, y0, x, y1), fill="#f0f0f0", width=2)
        draw.line((x0, y, x1, y), fill="#f0f0f0", width=2)
        draw.text((x - 26, y1 + 18), f"{xmin + frac * (xmax - xmin):.2g}", font=small_font, fill="#555555")
        label_y = ymin + frac * (ymax - ymin)
        draw.text((36, y - 13), f"{label_y:.2g}" if log_y else f"{label_y:.2g}", font=small_font, fill="#555555")
    for si, (name, pts) in enumerate(series.items()):
        color = colors[si % len(colors)]
        coords = []
        for x, y in pts:
            yy = math.log10(max(y, 1e-12)) if log_y else y
            px = x0 + (x - xmin) / max(1e-12, xmax - xmin) * (x1 - x0)
            py = y1 - (yy - ymin) / max(1e-12, ymax - ymin) * (y1 - y0)
            coords.append((px, py))
        if len(coords) > 1:
            draw.line(coords, fill=color, width=5)
        for px, py in coords:
            draw.ellipse((px - 7, py - 7, px + 7, py + 7), fill=color)
        legend_y = y0 + 32 + si * 42
        draw.line((x0 + 28, legend_y, x0 + 95, legend_y), fill=color, width=5)
        draw.text((x0 + 112, legend_y - 18), name, font=small_font, fill="#222222")
    draw_centered(draw, ((x0 + x1) / 2, 980), xlabel, font)
    draw.text((24, 62), ylabel, font=font, fill="#222222")
    img.save(path)


def bar_plot(rows: list[dict[str, object]], path: Path, title: str, ylabel: str, value_key: str) -> None:
    img = Image.new("RGB", (1700, 1040), "white")
    draw = ImageDraw.Draw(img)
    font = load_font(30)
    small_font = load_font(24)
    title_font = load_font(42, bold=True)
    draw_centered(draw, (850, 46), title, title_font)
    x0, y0, x1, y1 = 145, 110, 1605, 870
    draw.rectangle((x0, y0, x1, y1), outline="#dddddd", width=2)
    vals = [float(r[value_key]) for r in rows]
    ymax = max(vals) * 1.1
    for i in range(6):
        frac = i / 5
        y = y1 - frac * (y1 - y0)
        draw.line((x0, y, x1, y), fill="#f0f0f0", width=2)
        draw.text((38, y - 13), f"{ymax * frac:.2g}", font=small_font, fill="#555555")
    bar_w = (x1 - x0 - 40) / len(rows)
    for i, row in enumerate(rows):
        val = float(row[value_key])
        xx0 = x0 + 20 + i * bar_w
        xx1 = xx0 + bar_w * 0.68
        yy0 = y1 - val / ymax * (y1 - y0)
        color = [BLUE, ORANGE, GREEN, PURPLE, GRAY][i % 5]
        draw.rectangle((xx0, yy0, xx1, y1), fill=color)
        draw_centered(draw, ((xx0 + xx1) / 2, yy0 - 18), f"{val:.2g}", small_font)
        label = str(row["label"])
        draw_centered(draw, ((xx0 + xx1) / 2, y1 + 26), label, small_font)
    draw.text((24, 62), ylabel, font=font, fill="#222222")
    img.save(path)


def heatmap(values: np.ndarray, path: Path, title: str) -> None:
    side = values.shape[0]
    cell = 72
    pad = 150
    img = Image.new("RGB", (side * cell + 2 * pad, side * cell + 2 * pad), "white")
    draw = ImageDraw.Draw(img)
    font = load_font(30)
    title_font = load_font(36, bold=True)
    draw_centered(draw, (img.width / 2, 48), title, title_font)
    vmax = float(np.max(np.abs(values))) or 1.0
    for r in range(side):
        for c in range(side):
            v = float(values[r, c] / vmax)
            if v >= 0:
                color = (255, int(255 * (1 - 0.65 * v)), int(255 * (1 - 0.85 * v)))
            else:
                color = (int(255 * (1 + 0.85 * v)), int(255 * (1 + 0.65 * v)), 255)
            x = pad + c * cell
            y = pad + r * cell
            draw.rectangle((x, y, x + cell - 1, y + cell - 1), fill=color, outline="#ffffff")
    draw.text((pad, img.height - 82), "red: positive response, blue: negative response", font=font)
    draw.text((pad, img.height - 45), "normalized separately for each panel", font=font)
    img.save(path)


def gaussian_suite() -> None:
    rng = np.random.default_rng(11)
    rows_n: list[dict[str, object]] = []
    rows_mass: list[dict[str, object]] = []
    rows_order: list[dict[str, object]] = []
    rows_bulk: list[dict[str, object]] = []

    graph_specs = {
        "path": [(16, path_laplacian(16)), (32, path_laplacian(32)), (64, path_laplacian(64))],
        "cycle": [(16, cycle_laplacian(16)), (32, cycle_laplacian(32)), (64, cycle_laplacian(64))],
        "grid": [(16, grid_laplacian(4)), (36, grid_laplacian(6)), (64, grid_laplacian(8))],
        "tree": [(15, binary_tree_laplacian(4)), (31, binary_tree_laplacian(5)), (63, binary_tree_laplacian(6))],
    }

    for family, specs in graph_specs.items():
        for n, lap in specs:
            q = q_from_laplacian(lap, 0.3)
            order = list(range(n))
            amp, fill = amp_for_order(q, order)
            lam, resolvent = bulk_params(q)
            rows_n.append({"family": family, "N": n, "ar_amplification": amp, "fill": fill, "bulk_resolvent": resolvent})
            rows_bulk.append({"family": family, "N": n, "bulk_lambda": lam, "bulk_resolvent": resolvent})

    path64 = path_laplacian(64)
    for mass in [0.05, 0.1, 0.3, 1.0]:
        q = q_from_laplacian(path64, mass)
        for order_name, order in {
            "natural": list(range(64)),
            "center-out": center_out_path_order(64),
            "random": rng.permutation(64).tolist(),
        }.items():
            amp, fill = amp_for_order(q, order)
            rows_mass.append({"mass": mass, "order": order_name, "ar_amplification": amp, "fill": fill})
        _, resolvent = bulk_params(q)
        rows_mass.append({"mass": mass, "order": "bulk_resolvent", "ar_amplification": resolvent, "fill": 0})

    order_cases = [
        ("path-natural", path_laplacian(64), list(range(64))),
        ("path-center", path_laplacian(64), center_out_path_order(64)),
        ("grid-row", grid_laplacian(8), list(range(64))),
        ("grid-center", grid_laplacian(8), center_out_grid_order(8)),
        ("tree-bfs", binary_tree_laplacian(6), list(range(63))),
        ("tree-degree", binary_tree_laplacian(6), degree_order(binary_tree_laplacian(6))),
    ]
    for label, lap, order in order_cases:
        q = q_from_laplacian(lap, 0.3)
        amp, fill = amp_for_order(q, order)
        rows_order.append({"label": label, "amplification": amp, "fill": fill})

    write_csv(OUT_DIR / "gaussian_amplification_vs_N.csv", rows_n)
    write_csv(OUT_DIR / "gaussian_amplification_vs_mass.csv", rows_mass)
    write_csv(OUT_DIR / "gaussian_order_comparison.csv", rows_order)
    write_csv(OUT_DIR / "gaussian_bulk_contraction.csv", rows_bulk)

    series_n: dict[str, list[tuple[float, float]]] = {}
    for family in graph_specs:
        series_n[family] = [
            (float(r["N"]), float(r["ar_amplification"]))
            for r in rows_n
            if r["family"] == family
        ]
    line_plot(series_n, OUT_DIR / "gaussian_amplification_vs_N.png", "Triangular amplification versus graph size", "N", "log10 amplification", log_y=True)

    series_mass: dict[str, list[tuple[float, float]]] = {}
    for order_name in ["natural", "center-out", "random", "bulk_resolvent"]:
        series_mass[order_name] = [
            (float(r["mass"]), float(r["ar_amplification"]))
            for r in rows_mass
            if r["order"] == order_name
        ]
    line_plot(series_mass, OUT_DIR / "gaussian_amplification_vs_mass.png", "Long-correlation sensitivity on a path", "mass m", "log10 response scale", log_y=True)

    bar_plot(rows_order, OUT_DIR / "gaussian_order_comparison.png", "Ordering changes triangular amplification", "amplification", "amplification")

    steps = list(range(31))
    series_bulk: dict[str, list[tuple[float, float]]] = {}
    for family in graph_specs:
        lam = [float(r["bulk_lambda"]) for r in rows_bulk if r["family"] == family and int(r["N"]) == max(n for n, _ in graph_specs[family])][0]
        series_bulk[family] = [(float(k), lam**k) for k in steps]
    line_plot(series_bulk, OUT_DIR / "gaussian_bulk_contraction.png", "Bulk inherited-error contraction", "relaxation step", "relative error")

    side = 8
    q_grid = q_from_laplacian(grid_laplacian(side), 0.3)
    cov_grid = np.linalg.inv(q_grid)
    bias = np.zeros(side * side)
    bias[0] = 1.0
    row_response = triangular_mean_response(cov_grid, list(range(side * side)), bias).reshape(side, side)
    center_response = triangular_mean_response(cov_grid, center_out_grid_order(side), bias).reshape(side, side)
    write_csv(
        OUT_DIR / "gaussian_local_bias_heatmap.csv",
        [
            {"order": "row-major", "node": i, "response": float(v)}
            for i, v in enumerate(row_response.ravel())
        ]
        + [
            {"order": "center-out", "node": i, "response": float(v)}
            for i, v in enumerate(center_response.ravel())
        ],
    )
    heatmap(row_response, OUT_DIR / "gaussian_local_bias_row_major.png", "Grid AR response to top-left bias: row-major order")
    heatmap(center_response, OUT_DIR / "gaussian_local_bias_center_out.png", "Grid AR response to top-left bias: center-out order")


def parity_diagnostic() -> None:
    rows = []
    for n in [16, 32, 64, 128]:
        for flips in [1, 2, 3]:
            ar_success = 1.0 if flips % 2 == 0 else 0.0
            bulk_oracle_success = 1.0
            rows.append(
                {
                    "N": n,
                    "corruptions": flips,
                    "committed_no_revision_success": ar_success,
                    "bulk_one_bit_repair_success": bulk_oracle_success,
                    "nearest_valid_distance": flips % 2,
                }
            )
    write_csv(OUT_DIR / "parity_repair_diagnostic.csv", rows)

    plot_rows = []
    for flips in [1, 2, 3]:
        subset = [r for r in rows if int(r["corruptions"]) == flips and int(r["N"]) == 64][0]
        plot_rows.append({"label": f"{flips} flip(s) AR", "success": float(subset["committed_no_revision_success"])})
        plot_rows.append({"label": f"{flips} flip(s) bulk", "success": float(subset["bulk_one_bit_repair_success"])})
    bar_plot(plot_rows, OUT_DIR / "parity_repair_diagnostic.png", "Parity repair after full commitment", "repair success", "success")


def main() -> None:
    gaussian_suite()
    parity_diagnostic()


if __name__ == "__main__":
    main()
