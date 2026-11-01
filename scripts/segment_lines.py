"""CPU-only line candidate segmentation for ruled handwritten notebook pages.

Safety-first line candidate segmentation for ruled handwritten notebook pages.

Important difference from older versions:
- Full page width is retained by default. This avoids the old mask-based horizontal
  trimming, which could cut the beginning/end of faint handwriting.
- Vertical crop limits are refined from actual non-rule ink within each candidate
  band, then expanded by a safety margin.
- Output is still a candidate set and must be reviewed before transcription.
"""
from __future__ import annotations
import argparse
import csv
import hashlib
import re
from pathlib import Path
import cv2
import numpy as np

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def natural_key(path: Path):
    return [int(part) if part.isdigit() else part.lower() for part in re.split(r"(\d+)", path.name)]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def estimate_skew_angle(gray: np.ndarray) -> float:
    """Estimate global page rotation from long near-horizontal edges/rules."""
    h, w = gray.shape
    edges = cv2.Canny(gray, 50, 150, apertureSize=3)
    lines = cv2.HoughLinesP(
        edges, 1, np.pi / 180.0, threshold=max(35, int(w * 0.10)),
        minLineLength=max(60, int(w * 0.25)), maxLineGap=max(8, int(w * 0.025))
    )
    if lines is None:
        return 0.0
    candidates: list[tuple[float, float]] = []
    # OpenCV builds can return HoughLinesP in either (N, 1, 4) or (N, 4) form.
    # Flatten explicitly to 4-tuples so both layouts are handled safely.
    for x1, y1, x2, y2 in np.asarray(lines).reshape(-1, 4):
        dx, dy = float(x2 - x1), float(y2 - y1)
        length = float(np.hypot(dx, dy))
        if length < w * 0.22 or abs(dx) < 1:
            continue
        angle = float(np.degrees(np.arctan2(dy, dx)))
        if -10.0 <= angle <= 10.0:
            candidates.append((angle, length))
    if len(candidates) < 3:
        return 0.0
    # 0.5-degree bins; weighted median of the dominant bin neighbourhood.
    bins: dict[int, float] = {}
    for angle, length in candidates:
        key = int(round(angle * 2))
        bins[key] = bins.get(key, 0.0) + length
    best_bin = max(bins, key=bins.get)
    selected = [(a, length) for a, length in candidates if abs(int(round(a * 2)) - best_bin) <= 1]
    selected.sort(key=lambda item: item[0])
    total_weight = sum(weight for _, weight in selected)
    cumulative = 0.0
    for angle, weight in selected:
        cumulative += weight
        if cumulative >= total_weight / 2:
            return float(np.clip(angle, -7.0, 7.0))
    return 0.0


def rotate_page(color: np.ndarray, angle: float) -> np.ndarray:
    """Deskew while expanding the canvas so page corners/text are not clipped."""
    if abs(angle) < 0.35:
        return color.copy()
    h, w = color.shape[:2]
    center = (w / 2.0, h / 2.0)
    matrix = cv2.getRotationMatrix2D(center, angle, 1.0)
    cos_a = abs(matrix[0, 0])
    sin_a = abs(matrix[0, 1])
    new_w = int(round(h * sin_a + w * cos_a))
    new_h = int(round(h * cos_a + w * sin_a))
    matrix[0, 2] += (new_w / 2.0) - center[0]
    matrix[1, 2] += (new_h / 2.0) - center[1]
    return cv2.warpAffine(color, matrix, (new_w, new_h), flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT, borderValue=(245, 245, 245))


def make_masks(gray: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return (grid_ink, rule_mask, text_mask)."""
    h, w = gray.shape
    block = max(31, min(71, int(round(w * 0.065)) | 1))
    if block % 2 == 0:
        block += 1

    # Lower-C mask helps reveal the mostly horizontal notebook rules and supports
    # line-pitch estimation. Higher-C mask is stricter for deciding whether a
    # grid band actually contains dark handwriting (fewer faint rules/shadows).
    grid_ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 9
    )
    text_ink = cv2.adaptiveThreshold(
        gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY_INV, block, 21
    )

    close_len = max(9, int(round(w * 0.045)))
    closed = cv2.morphologyEx(
        grid_ink, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (close_len, 1)), iterations=1
    )
    horizontal_len = max(35, int(round(w * 0.18)))
    rules = cv2.morphologyEx(
        closed, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (horizontal_len, 1)), iterations=1
    )
    reconnect_len = max(9, int(round(w * 0.10)))
    rules = cv2.morphologyEx(
        rules, cv2.MORPH_CLOSE,
        cv2.getStructuringElement(cv2.MORPH_RECT, (reconnect_len, 1)), iterations=1
    )
    # Use the stricter local threshold as a content mask. Do not subtract the
    # full rule mask here: handwriting often runs exactly on top of notebook
    # rules, and a line detector can otherwise erase real letters from the
    # content score. The high-C threshold suppresses many faint rules already.
    text_mask = text_ink
    # A very small opening reduces isolated photo noise but preserves pencil strokes.
    text_mask = cv2.morphologyEx(
        text_mask, cv2.MORPH_OPEN,
        cv2.getStructuringElement(cv2.MORPH_RECT, (2, 2)), iterations=1
    )
    return grid_ink, rules, text_mask


def _estimate_pitch(rule_mask: np.ndarray) -> tuple[int, float]:
    h, w = rule_mask.shape
    projection = np.count_nonzero(rule_mask, axis=1).astype(np.float64)
    # Suppress the zero-lag bias and compare normalized autocorrelation over
    # plausible notebook-line spacing. Pitch is estimated separately per page.
    centered = projection - projection.mean()
    low = max(16, int(round(h * 0.020)))
    high = min(52, int(round(h * 0.060)))
    if high <= low:
        return max(20, int(round(h * 0.035))), 0.0
    scores: list[tuple[int, float]] = []
    for lag in range(low, high + 1):
        a, b = centered[:-lag], centered[lag:]
        denom = float(np.linalg.norm(a) * np.linalg.norm(b)) + 1e-9
        scores.append((lag, float(np.dot(a, b) / denom)))
    pitch, score = max(scores, key=lambda item: item[1])
    return int(pitch), float(score)


def detect_grid_centers(rule_mask: np.ndarray, pitch: int) -> list[int]:
    h, w = rule_mask.shape
    projection = np.count_nonzero(rule_mask, axis=1).astype(np.float32)
    # Select the phase with the strongest repeated line evidence.
    phase_scores = [float(np.sum(projection[phase::pitch])) for phase in range(pitch)]
    phase = int(np.argmax(phase_scores))
    centers: list[int] = []
    search_radius = max(2, int(round(pitch * 0.20)))
    for nominal in range(phase, h, pitch):
        start = max(0, nominal - search_radius)
        end = min(h, nominal + search_radius + 1)
        if end <= start:
            continue
        center = start + int(np.argmax(projection[start:end]))
        # Preserve a regular grid even if a particular ruled line is faint.
        if centers and center - centers[-1] < pitch * 0.65:
            continue
        centers.append(int(center))
    return centers


def band_has_text(text_mask: np.ndarray, y1: int, y2: int, width: int) -> tuple[bool, int]:
    band = text_mask[y1:y2, :]
    if band.size == 0:
        return False, 0
    ink_pixels = int(np.count_nonzero(band))
    row_counts = np.count_nonzero(band, axis=1)
    col_counts = np.count_nonzero(band, axis=0)
    row_peak = int(row_counts.max()) if len(row_counts) else 0
    active_cols = int(np.count_nonzero(col_counts >= max(2, int((y2 - y1) * 0.08))))
    active_rows = int(np.count_nonzero(row_counts >= max(3, int(round(width * 0.006)))) )
    # Rule lines and page edges tend to occupy only one or two rows. Require
    # visible ink across several rows, while keeping a low threshold for faint
    # handwriting. Blank candidates can be excluded manually later.
    pixel_threshold = max(25, int(round(width * 0.055)))
    keep = (ink_pixels >= pixel_threshold and
            row_peak >= max(4, int(round(width * 0.005))) and
            active_cols >= max(5, int(round(width * 0.010))) and
            active_rows >= 3)
    return keep, ink_pixels



def detect_bands(grid_ink: np.ndarray, rules: np.ndarray, text_mask: np.ndarray) -> tuple[list[tuple[int, int, int]], str, int, float]:
    h, w = grid_ink.shape
    pitch, confidence = _estimate_pitch(rules)
    if confidence < 0.20 or not np.any(rules):
        # Rare fallback for images without a stable ruled-paper pattern.
        projection = np.count_nonzero(text_mask, axis=1).astype(np.float32)
        smooth_win = max(3, min(9, int(round(h * 0.006)) | 1))
        smooth = np.convolve(projection, np.ones(smooth_win, dtype=np.float32) / smooth_win, mode="same")
        active = smooth >= max(4.0, w * 0.010)
        idx = np.flatnonzero(active)
        raw: list[tuple[int, int]] = []
        if len(idx):
            st = pr = int(idx[0])
            gap = max(3, min(8, int(round(h * 0.006))))
            for y in idx[1:]:
                y = int(y)
                if y - pr > gap + 1:
                    raw.append((st, pr + 1)); st = y
                pr = y
            raw.append((st, pr + 1))
        bands: list[tuple[int, int, int]] = []
        for y1, y2 in raw:
            if y2 - y1 < max(7, int(h * 0.008)):
                continue
            keep, pix = band_has_text(text_mask, y1, y2, w)
            if keep:
                bands.append((y1, y2, pix))
        return bands, "projection_fallback", pitch, confidence

    centers = detect_grid_centers(rules, pitch)
    bands = []
    # Notebook rulings are close to the text baselines. Crop a little under half
    # a pitch above/below each detected line to reduce fragments of neighbouring
    # rows, while leaving a small safety margin in the final saved crop.
    half_height = max(9, int(round(pitch * 0.45)))
    for center in centers:
        y1 = max(0, int(center - half_height))
        y2 = min(h, int(center + half_height + 1))
        keep, pix = band_has_text(text_mask, y1, y2, w)
        if keep:
            bands.append((y1, y2, pix))
    return bands, "ruled_grid", pitch, confidence


def make_debug_image(color: np.ndarray, bands: list[tuple[int, int, int]], source_name: str,
                     angle: float, method: str, pitch: int, confidence: float,
                     crop_pad_y: int = 0) -> np.ndarray:
    """Preview with a gutter so numbers/header do not cover handwriting."""
    h, w = color.shape[:2]
    left_margin, top_margin = 34, 28
    debug = np.full((h + top_margin + 4, w + left_margin + 4, 3), 246, dtype=np.uint8)
    debug[top_margin:top_margin + h, left_margin:left_margin + w] = color
    for n, (raw_y1, raw_y2, _pix) in enumerate(bands, start=1):
        y1 = max(0, raw_y1 - crop_pad_y)
        y2 = min(h, raw_y2 + crop_pad_y)
        cv2.rectangle(debug, (left_margin + 2, top_margin + y1),
                      (left_margin + w - 3, top_margin + max(y1 + 1, y2 - 1)),
                      (20, 30, 230), 2)
        # Put the candidate index in the left gutter instead of on top of text.
        cv2.putText(debug, str(n), (3, min(debug.shape[0] - 5, top_margin + y1 + 17)),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (20, 30, 230), 2, cv2.LINE_AA)
    label = f"{source_name} | {len(bands)} candidates | {method} | pitch {pitch}px | skew {angle:.1f}deg"
    cv2.putText(debug, label[:120], (left_margin + 5, 19), cv2.FONT_HERSHEY_SIMPLEX,
                0.42, (180, 40, 20), 1, cv2.LINE_AA)
    return debug



def refine_vertical_bounds(
    content_mask: np.ndarray,
    y1: int,
    y2: int,
    pitch: int,
    full_height: int,
    full_width: int,
    pad_ratio: float,
) -> tuple[int, int]:
    """Expand around ink actually present in the candidate window.

    We deliberately keep the crop wider vertically than the detected ink extent,
    since thin pencil strokes may disappear from the binary mask. The band is
    restricted to the current candidate window so neighbouring rows are less
    likely to be pulled into this crop.
    """
    local = content_mask[max(0, y1):min(full_height, y2), :]
    if local.size == 0:
        pad = max(7, int(round(max(1, pitch) * max(0.0, pad_ratio))))
        return max(0, y1 - pad), min(full_height, y2 + pad)

    row_counts = np.count_nonzero(local, axis=1)
    # Low threshold: pencil writing can be faint and sparse. Rule lines have
    # already been suppressed in content_mask, and a safety pad is added below.
    row_threshold = max(2, int(round(full_width * 0.0018)))
    active = np.flatnonzero(row_counts >= row_threshold)
    if len(active) == 0:
        pad = max(7, int(round(max(1, pitch) * max(0.0, pad_ratio))))
        return max(0, y1 - pad), min(full_height, y2 + pad)

    ink_top = max(0, y1) + int(active[0])
    ink_bottom = max(0, y1) + int(active[-1]) + 1
    pad = max(7, int(round(max(1, pitch) * max(0.0, pad_ratio))))
    top = max(0, ink_top - pad)
    bottom = min(full_height, ink_bottom + pad)

    # Keep at least the original candidate band, even if thresholding suppresses
    # a stroke that reaches the band boundary.
    top = min(top, max(0, y1))
    bottom = max(bottom, min(full_height, y2))
    return int(top), int(bottom)

def main() -> None:
    parser = argparse.ArgumentParser(description="Segmentasi kandidat baris tulisan tangan (CPU).")
    parser.add_argument("--input", default="data/raw/pages", help="Folder gambar halaman asli")
    parser.add_argument("--lines", default="data/processed/lines", help="Folder output crop baris")
    parser.add_argument("--preview", default="outputs/segmentation_preview", help="Folder gambar pratinjau")
    parser.add_argument("--annotations", default="data/annotations/line_annotations.csv", help="Lokasi CSV anotasi")
    parser.add_argument("--max-pages", type=int, default=0, help="Batasi jumlah halaman untuk uji coba; 0 = semua halaman")
    parser.add_argument("--pad-ratio", type=float, default=0.22,
                        help="Margin vertikal tambahan setelah batas tinta (default 0.22 dari pitch)")
    parser.add_argument("--trim-horizontal", action="store_true",
                        help="Mode eksperimental: trim kiri/kanan dengan margin besar. Default aman adalah lebar halaman penuh.")
    args = parser.parse_args()

    input_dir, lines_dir, preview_dir, annotations_path = map(Path, (args.input, args.lines, args.preview, args.annotations))
    if not input_dir.exists():
        raise SystemExit(f"Folder input tidak ditemukan: {input_dir.resolve()}\nEkstrak gambar asli ke folder tersebut atau gunakan --input <folder>.")
    images = sorted((p for p in input_dir.rglob("*") if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=natural_key)
    if args.max_pages > 0:
        images = images[:args.max_pages]
    if not images:
        raise SystemExit(f"Tidak ada file gambar di {input_dir.resolve()}")

    lines_dir.mkdir(parents=True, exist_ok=True)
    preview_dir.mkdir(parents=True, exist_ok=True)
    annotations_path.parent.mkdir(parents=True, exist_ok=True)
    hashes: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    total_crops = 0
    print(f"Menemukan {len(images)} halaman. Segmentasi CPU: deskew + grid garis buku + batas crop berbasis tinta.")
    print("Mode horizontal: trim eksperimental" if args.trim_horizontal else "Mode horizontal: LEBAR HALAMAN PENUH (aman; tidak memangkas awal/akhir baris)")

    for page_num, image_path in enumerate(images, start=1):
        try:
            digest = sha256_file(image_path)
            duplicate_of = hashes.get(digest, "")
            if not duplicate_of:
                hashes[digest] = image_path.name
            original = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
            if original is None:
                raise ValueError("Gambar tidak bisa dibaca OpenCV")
            gray0 = cv2.cvtColor(original, cv2.COLOR_BGR2GRAY)
            angle = estimate_skew_angle(gray0)
            color = rotate_page(original, angle)
            gray = cv2.cvtColor(color, cv2.COLOR_BGR2GRAY)
            grid_ink, rules, text_mask = make_masks(gray)
            # Use ruled lines to estimate spacing, but remove them from the
            # *content mask* used for candidate selection. Otherwise notebook
            # rules make blank rows look like text.
            rule_exclusion = cv2.dilate(
                rules, cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3)), iterations=1
            )
            content_mask = cv2.bitwise_and(text_mask, cv2.bitwise_not(rule_exclusion))
            bands, method, pitch, confidence = detect_bands(grid_ink, rules, content_mask)

            h, w = gray.shape
            # Create the final crop coordinates first so preview boxes exactly
            # match the images that will be written to disk.
            crop_bands: list[tuple[int, int, int]] = []
            crop_specs: list[tuple[int, int, int, int]] = []
            safe_pad = max(7, int(round(pitch * max(0.0, args.pad_ratio))))
            for y1, y2, pix in bands:
                top, bottom = refine_vertical_bounds(
                    content_mask, y1, y2, pitch, h, w, args.pad_ratio
                )
                if args.trim_horizontal:
                    # Experimental only. Use a wide margin; default deliberately
                    # keeps full width to avoid cropping faint first/last characters.
                    band_mask = content_mask[top:bottom, :]
                    col_counts = np.count_nonzero(band_mask, axis=0)
                    col_threshold = max(1, int((bottom - top) * 0.035))
                    active_x = np.flatnonzero(col_counts >= col_threshold)
                    pad_x = max(48, int(round(w * 0.08)))
                    if len(active_x) >= 2:
                        left = max(0, int(active_x[0]) - pad_x)
                        right = min(w, int(active_x[-1]) + 1 + pad_x)
                    else:
                        left, right = 0, w
                else:
                    left, right = 0, w
                if bottom <= top:
                    continue
                crop_bands.append((top, bottom, pix))
                crop_specs.append((left, top, right, bottom))

            debug = make_debug_image(color, crop_bands, image_path.name, angle, method, pitch,
                                     confidence, crop_pad_y=0)
            debug_path = preview_dir / f"{image_path.stem}_boxes.jpg"
            cv2.imwrite(str(debug_path), debug, [cv2.IMWRITE_JPEG_QUALITY, 93])

            for n, ((y1, y2, _pix), (left, top, right, bottom)) in enumerate(zip(crop_bands, crop_specs), start=1):
                crop = color[top:bottom, left:right]
                if crop.size == 0 or crop.shape[0] < 7 or crop.shape[1] < 12:
                    continue
                line_id = f"{image_path.stem}_line_{n:03d}"
                crop_path = lines_dir / f"{line_id}.png"
                cv2.imwrite(str(crop_path), crop, [cv2.IMWRITE_PNG_COMPRESSION, 3])
                rows.append({
                    "line_id": line_id,
                    "source_page": image_path.name,
                    "image_path": crop_path.as_posix(),
                    "transcription": "",
                    "review_status": "pending",
                    "split": "",
                    "duplicate_source_page": duplicate_of,
                    "deskew_angle_deg": f"{angle:.2f}",
                    "segmentation_method": method,
                    "grid_pitch_px": str(pitch),
                    "grid_confidence": f"{confidence:.3f}",
                    "crop_x1": str(left),
                    "crop_y1": str(top),
                    "crop_x2": str(right),
                    "crop_y2": str(bottom),
                    "crop_padding_y_px": str(safe_pad),
                    "debug_image": debug_path.as_posix(),
                })
                total_crops += 1
            print(f"[{page_num:02d}/{len(images):02d}] {image_path.name}: {len(bands)} kandidat; metode={method}; pitch={pitch}px; skew={angle:.1f}°" +
                  (f"; duplikat identik dari {duplicate_of}" if duplicate_of else ""))
        except Exception as exc:
            print(f"[GAGAL] {image_path}: {exc}")

    fields = ["line_id", "source_page", "image_path", "transcription", "review_status", "split",
              "duplicate_source_page", "deskew_angle_deg", "segmentation_method", "grid_pitch_px",
              "grid_confidence", "crop_x1", "crop_y1", "crop_x2", "crop_y2",
              "crop_padding_y_px", "debug_image"]
    with annotations_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    print("\nSegmentasi kandidat selesai.")
    print(f"Jumlah potongan: {total_crops}")
    print(f"CSV awal: {annotations_path.resolve()}")
    print(f"Potongan: {lines_dir.resolve()}")
    print(f"Pratinjau: {preview_dir.resolve()}")
    print("Mode aman mempertahankan lebar halaman penuh agar huruf awal/akhir tidak terpotong oleh trimming horizontal.")
    print("Batas vertikal diambil dari rentang tinta lokal dan diperluas dengan margin keselamatan.")
    print("Tetap periksa crop: tidak ada segmentasi otomatis yang bisa menjamin 100% pada foto perspektif, tulisan yang menyentuh baris tetangga, atau bayangan berat.")

if __name__ == "__main__":
    main()
