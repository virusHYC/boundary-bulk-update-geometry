import csv
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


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


def conditional_matrix(cov: np.ndarray, order: list[int]) -> np.ndarray:
    n = cov.shape[0]
    a_order = np.zeros((n, n), dtype=float)
    for k, idx in enumerate(order):
        if k == 0:
            continue
        prev = order[:k]
        coeff = cov[idx, prev] @ np.linalg.inv(cov[np.ix_(prev, prev)])
        a_order[k, :k] = coeff
    return a_order


def center_out_order(n: int) -> list[int]:
    center = (n - 1) // 2
    order = [center]
    for r in range(1, n):
        left = center - r
        right = center + r
        if left >= 0:
            order.append(left)
        if right < n:
            order.append(right)
        if len(order) == n:
            break
    return order


def draw_centered(draw: ImageDraw.ImageDraw, xy: tuple[float, float], text: str, font, fill="black") -> None:
    box = draw.textbbox((0, 0), text, font=font)
    w = box[2] - box[0]
    h = box[3] - box[1]
    draw.text((xy[0] - w / 2, xy[1] - h / 2), text, font=font, fill=fill)


def draw_plot(rows: list[dict[str, float]], bulk_lambda: float, out_path: Path) -> None:
    width, height = 1900, 840
    img = Image.new("RGB", (width, height), "white")
    draw = ImageDraw.Draw(img)
    font = load_font(30)
    small_font = load_font(25)
    title_font = load_font(42, bold=True)

    draw_centered(draw, (width / 2, 44), "Gaussian path field diagnostic, N=30", title_font)

    # Left panel: amplification bars.
    left = (105, 105, 925, 700)
    lx0, ly0, lx1, ly1 = left
    draw.rectangle(left, outline="#dddddd", width=2)
    draw_centered(draw, ((lx0 + lx1) / 2, ly0 + 30), "Triangular order versus bulk resolvent", font)

    amps = [float(r["amplification"]) for r in rows]
    max_amp = max(amps) * 1.08
    bar_w = (lx1 - lx0 - 115) / len(rows)
    for yfrac in np.linspace(0, 1, 5):
        y = ly1 - 65 - yfrac * (ly1 - ly0 - 135)
        draw.line((lx0 + 75, y, lx1 - 25, y), fill="#eeeeee", width=2)
        draw.text((lx0 + 15, y - 14), f"{max_amp * yfrac:.1f}", font=small_font, fill="#555555")
    for i, row in enumerate(rows):
        amp = float(row["amplification"])
        x0 = lx0 + 85 + i * bar_w + 8
        x1 = x0 + bar_w * 0.58
        y0 = ly1 - 65 - (amp / max_amp) * (ly1 - ly0 - 135)
        color = "#31688e" if i < len(rows) - 1 else "#b15d2a"
        draw.rectangle((x0, y0, x1, ly1 - 65), fill=color)
        draw_centered(draw, ((x0 + x1) / 2, y0 - 18), f"{amp:.1f}", small_font)
        label = str(row["method"]).replace("left-to-right", "left-right").replace("right-to-left", "right-left")
        draw_centered(draw, ((x0 + x1) / 2, ly1 - 34), label, small_font)
    draw.text((lx0 + 210, ly0 + 60), "mean-bias amplification", font=small_font, fill="#222222")

    # Right panel: inherited error curve.
    right = (1000, 105, 1795, 700)
    rx0, ry0, rx1, ry1 = right
    draw.rectangle(right, outline="#dddddd", width=2)
    draw_centered(draw, ((rx0 + rx1) / 2, ry0 + 30), "Revision can damp inherited perturbations", font)
    px0, py0, px1, py1 = rx0 + 85, ry0 + 150, rx1 - 35, ry1 - 70
    for yfrac in np.linspace(0, 1, 5):
        y = py1 - yfrac * (py1 - py0)
        draw.line((px0, y, px1, y), fill="#eeeeee", width=2)
        draw.text((rx0 + 18, y - 14), f"{yfrac:.2f}", font=small_font, fill="#555555")
    steps = np.arange(0, 31)
    xcoords = px0 + steps / steps[-1] * (px1 - px0)
    ar = np.ones_like(steps, dtype=float)
    bulk = bulk_lambda**steps
    for series, color in [(ar, "#b15d2a"), (bulk, "#31688e")]:
        pts = [
            (float(x), float(py1 - y * (py1 - py0)))
            for x, y in zip(xcoords, series)
        ]
        draw.line(pts, fill=color, width=5)
    draw.line((px0, py1, px1, py1), fill="#222222", width=2)
    draw.line((px0, py0, px0, py1), fill="#222222", width=2)
    draw.text((px0, py1 + 18), "0", font=small_font)
    draw.text((px1 - 25, py1 + 18), "30", font=small_font)
    draw_centered(draw, ((px0 + px1) / 2, ry1 - 25), "relaxation steps", font)
    draw.text((rx0 + 18, ry0 + 78), "relative inherited error", font=small_font, fill="#222222")
    draw.line((rx0 + 420, ry0 + 92, rx0 + 495, ry0 + 92), fill="#b15d2a", width=5)
    draw.text((rx0 + 510, ry0 + 76), "committed AR error", font=small_font, fill="#222222")
    draw.line((rx0 + 420, ry0 + 128, rx0 + 495, ry0 + 128), fill="#31688e", width=5)
    draw.text((rx0 + 510, ry0 + 112), "bulk contraction", font=small_font, fill="#222222")

    draw_centered(
        draw,
        (width / 2, 790),
        "The figure is diagnostic: triangular bias is shaped by ordering, while bulk error is shaped by spectral contraction.",
        small_font,
        fill="#333333",
    )
    img.save(out_path)


def main() -> None:
    out_dir = Path(__file__).resolve().parent
    n = 30
    mass = 0.35
    q = mass**2 * np.eye(n) + path_laplacian(n)
    cov = np.linalg.inv(q)

    rng = np.random.default_rng(7)
    orderings = {
        "left-to-right": list(range(n)),
        "right-to-left": list(reversed(range(n))),
        "center-out": center_out_order(n),
        "random": rng.permutation(n).tolist(),
    }

    rows = []
    for name, order in orderings.items():
        a = conditional_matrix(cov, order)
        amp = np.linalg.norm(np.linalg.inv(np.eye(n) - a), ord=2)
        fill = int(np.count_nonzero(np.abs(a) > 1e-10))
        rows.append({"method": name, "amplification": amp, "fill": fill})

    evals = np.linalg.eigvalsh(q)
    eta = 2.0 / (evals[0] + evals[-1])
    bulk_lambda = float(np.max(np.abs(1.0 - eta * evals)))
    bulk_stationary = float(1.0 / evals[0])
    rows.append(
        {
            "method": "bulk stationary",
            "amplification": bulk_stationary,
            "fill": 0,
        }
    )

    csv_path = out_dir / "gaussian_geometry_diagnostic.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["method", "amplification", "fill"])
        writer.writeheader()
        writer.writerows(rows)

    draw_plot(rows, bulk_lambda, out_dir / "gaussian_geometry_diagnostic.png")


if __name__ == "__main__":
    main()
