from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import cv2

HEADER_H = 30  # header di luar area foto agar tidak menutupi baris pertama

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp", ".tif", ".tiff"}


def natural_key(path: Path):
    import re
    return [int(x) if x.isdigit() else x.lower() for x in re.split(r"(\d+)", path.name)]


def load_images(root: Path, recursive: bool = True) -> list[Path]:
    it = root.rglob("*") if recursive else root.glob("*")
    return sorted((p for p in it if p.is_file() and p.suffix.lower() in IMAGE_EXTS), key=natural_key)


def load_json(path: Path) -> dict[str, Any]:
    if path.exists():
        try:
            return json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            print(f"Peringatan: state {path} tidak bisa dibaca; memulai state kosong.")
    return {"pages": {}}


def save_json(path: Path, state: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def view_image(image, max_w: int, max_h: int):
    h, w = image.shape[:2]
    scale = min(max_w / w, max_h / h, 1.0)
    vw, vh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    view = cv2.resize(image, (vw, vh), interpolation=cv2.INTER_AREA if scale < 1 else cv2.INTER_LINEAR)
    return view, scale


def draw_overlay(view, boxes, scale, active=None, page_no=1, total=1, page_name=""):
    # Sisakan pita header DI LUAR foto. Versi sebelumnya menggambar header
    # di atas 25 piksel pertama foto, sehingga baris tulisan paling atas tertutup.
    canvas = cv2.copyMakeBorder(
        view.copy(), HEADER_H, 0, 0, 0,
        cv2.BORDER_CONSTANT, value=(245, 245, 245)
    )
    for idx, (x1, y1, x2, y2) in enumerate(boxes, start=1):
        a = (int(round(x1 * scale)), int(round(y1 * scale)) + HEADER_H)
        b = (int(round(x2 * scale)), int(round(y2 * scale)) + HEADER_H)
        cv2.rectangle(canvas, a, b, (40, 190, 30), 2)
        label_y = max(HEADER_H + 14, a[1] - 3)
        cv2.putText(canvas, str(idx), (max(2, a[0] + 3), label_y),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.48, (30, 100, 10), 2, cv2.LINE_AA)
    if active is not None:
        p1, p2 = active
        p1 = (p1[0], p1[1] + HEADER_H)
        p2 = (p2[0], p2[1] + HEADER_H)
        cv2.rectangle(canvas, p1, p2, (0, 80, 255), 2)
    header = f"{page_no}/{total} {page_name} | boxes: {len(boxes)} | drag kotak; U undo; N next; S save; Q quit"
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1] - 1, HEADER_H - 1), (245, 245, 245), -1)
    cv2.putText(canvas, header, (7, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    return canvas


def make_crop(image, box, pad_x: int, pad_y: int):
    h, w = image.shape[:2]
    x1, y1, x2, y2 = box
    x1 = max(0, x1 - pad_x)
    y1 = max(0, y1 - pad_y)
    x2 = min(w, x2 + pad_x)
    y2 = min(h, y2 + pad_y)
    if x2 <= x1 or y2 <= y1:
        return None
    return image[y1:y2, x1:x2].copy(), (x1, y1, x2, y2)


def export_outputs(state, output_dir: Path, csv_path: Path, pad_x: int, pad_y: int):
    output_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    pages = state.get("pages", {})
    for source_name in sorted(pages, key=lambda s: natural_key(Path(s))):
        record = pages[source_name]
        source_path = Path(record.get("source_path", ""))
        if not source_path.exists():
            continue
        image = cv2.imread(str(source_path), cv2.IMREAD_COLOR)
        if image is None:
            print(f"Peringatan: gagal membaca {source_path}; dilewati saat export.")
            continue
        for idx, box in enumerate(record.get("boxes", []), start=1):
            result = make_crop(image, box, pad_x, pad_y)
            if result is None:
                continue
            crop, crop_box = result
            crop_name = f"{source_path.stem}_line_{idx:03d}.png"
            crop_path = output_dir / crop_name
            if not cv2.imwrite(str(crop_path), crop):
                print(f"Peringatan: gagal menulis {crop_path}")
                continue
            x1, y1, x2, y2 = crop_box
            rows.append({
                "line_id": f"{source_path.stem}_line_{idx:03d}",
                "source_page": source_name,
                "image_path": crop_path.as_posix(),
                "x1": x1, "y1": y1, "x2": x2, "y2": y2,
                "transcription": "",
                "status": "pending_transcription",
            })
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=[
            "line_id", "source_page", "image_path", "x1", "y1", "x2", "y2", "transcription", "status"
        ])
        writer.writeheader()
        writer.writerows(rows)
    print(f"Export selesai: {len(rows)} crop -> {output_dir}")
    print(f"CSV anotasi: {csv_path}")


def main():
    parser = argparse.ArgumentParser(description="Segmentasi baris tulisan tangan dengan kotak manual (CPU, OpenCV).")
    parser.add_argument("--input", default="data/raw/pages", help="Folder gambar halaman asli")
    parser.add_argument("--output", default="data/processed/manual_lines", help="Folder crop output")
    parser.add_argument("--annotations", default="data/annotations/manual_lines.csv", help="CSV metadata untuk labeling")
    parser.add_argument("--state", default="outputs/manual_segment_state.json", help="File state agar progres bisa dilanjutkan")
    parser.add_argument("--max-pages", type=int, default=0, help="Batasi jumlah halaman (0 = semua)")
    parser.add_argument("--pad-x", type=int, default=8, help="Tambahan margin horizontal dalam piksel asli")
    parser.add_argument("--pad-y", type=int, default=6, help="Tambahan margin vertikal dalam piksel asli")
    parser.add_argument("--max-width", type=int, default=1100, help="Lebar maksimum pratinjau")
    parser.add_argument("--max-height", type=int, default=700, help="Tinggi maksimum foto (header terpisah di atas foto)")
    args = parser.parse_args()

    input_dir = Path(args.input).resolve()
    output_dir = Path(args.output).resolve()
    csv_path = Path(args.annotations).resolve()
    state_path = Path(args.state).resolve()
    if not input_dir.exists():
        raise SystemExit(f"Folder input tidak ditemukan: {input_dir}")

    images = load_images(input_dir)
    if args.max_pages > 0:
        images = images[:args.max_pages]
    if not images:
        raise SystemExit(f"Tidak ada gambar yang ditemukan di {input_dir}")

    state = load_json(state_path)
    state.setdefault("pages", {})
    print("SEGMENTASI MANUAL BERBANTUAN — CPU")
    print("Drag mouse kiri untuk membuat kotak di sekeliling SATU baris tulisan.")
    print("Kotak sebaiknya mencakup semua kata dan sedikit ruang di atas/bawahnya.")
    print("Tombol: U=undo kotak terakhir, C=hapus semua kotak di halaman ini, S=simpan, N=simpan+berikutnya,")
    print("        P=simpan+sebelumnya, Q=simpan+export+keluar, Esc=keluar tanpa mengubah halaman saat ini.")
    print("Semua box disimpan sebagai state, jadi progres halaman yang sudah disimpan bisa dilanjutkan.")

    idx = 0
    window = "Manual line segmentation | HTR"
    cv2.namedWindow(window, cv2.WINDOW_AUTOSIZE)

    while 0 <= idx < len(images):
        source = images[idx]
        image = cv2.imread(str(source), cv2.IMREAD_COLOR)
        if image is None:
            print(f"[SKIP] Tidak bisa membaca: {source}")
            idx += 1
            continue
        h, w = image.shape[:2]
        rel_name = str(source.relative_to(input_dir))
        page_key = rel_name
        old = state["pages"].get(page_key, {})
        boxes = [list(map(int, b)) for b in old.get("boxes", [])]
        state["pages"][page_key] = {"source_path": str(source), "boxes": boxes}
        view, scale = view_image(image, args.max_width, args.max_height)
        dragging = {"active": False, "start": None, "end": None}

        def mouse_cb(event, x, y, flags, _param):
            view_h, view_w = view.shape[:2]
            # Header tidak termasuk area foto. Klik pada header diabaikan.
            if event == cv2.EVENT_LBUTTONDOWN:
                if y < HEADER_H:
                    return
                y_img = max(0, min(view_h - 1, y - HEADER_H))
                x_img = max(0, min(view_w - 1, x))
                dragging["active"] = True
                dragging["start"] = (x_img, y_img)
                dragging["end"] = (x_img, y_img)
            elif event == cv2.EVENT_MOUSEMOVE and dragging["active"]:
                y_img = max(0, min(view_h - 1, y - HEADER_H))
                x_img = max(0, min(view_w - 1, x))
                dragging["end"] = (x_img, y_img)
            elif event == cv2.EVENT_LBUTTONUP and dragging["active"]:
                y_img = max(0, min(view_h - 1, y - HEADER_H))
                x_img = max(0, min(view_w - 1, x))
                dragging["end"] = (x_img, y_img)
                x0, y0 = dragging["start"]
                x1, y1 = dragging["end"]
                dragging["active"] = False
                if abs(x1 - x0) >= 12 and abs(y1 - y0) >= 6:
                    bx1 = int(round(min(x0, x1) / scale))
                    by1 = int(round(min(y0, y1) / scale))
                    bx2 = int(round(max(x0, x1) / scale))
                    by2 = int(round(max(y0, y1) / scale))
                    bx1 = max(0, min(w - 1, bx1)); bx2 = max(1, min(w, bx2))
                    by1 = max(0, min(h - 1, by1)); by2 = max(1, min(h, by2))
                    if bx2 > bx1 and by2 > by1:
                        boxes.append([bx1, by1, bx2, by2])
                        state["pages"][page_key]["boxes"] = boxes
                        state["pages"][page_key]["source_path"] = str(source)
                        save_json(state_path, state)
                        print(f"  + Box {len(boxes)}: ({bx1}, {by1}) - ({bx2}, {by2})")
                dragging["start"] = None
                dragging["end"] = None

        cv2.setMouseCallback(window, mouse_cb)
        while True:
            active = None
            if dragging["active"] and dragging["start"] and dragging["end"]:
                active = (dragging["start"], dragging["end"])
            canvas = draw_overlay(view, boxes, scale, active, idx + 1, len(images), source.name)
            cv2.imshow(window, canvas)
            key = cv2.waitKey(25) & 0xFF
            if key == 255:
                continue
            if key in (ord("u"), ord("U")):
                if boxes:
                    boxes.pop()
                    state["pages"][page_key]["boxes"] = boxes
                    save_json(state_path, state)
                print(f"  Undo. Box tersisa: {len(boxes)}")
            elif key in (ord("c"), ord("C")):
                boxes.clear()
                state["pages"][page_key]["boxes"] = boxes
                save_json(state_path, state)
                print("  Semua box halaman ini dihapus.")
            elif key in (ord("s"), ord("S")):
                state["pages"][page_key]["boxes"] = boxes
                state["pages"][page_key]["source_path"] = str(source)
                save_json(state_path, state)
                export_outputs(state, output_dir, csv_path, args.pad_x, args.pad_y)
                print(f"  Tersimpan: {source.name} ({len(boxes)} box). Lanjutkan menggambar atau tekan N.")
            elif key in (ord("n"), ord("N")):
                state["pages"][page_key]["boxes"] = boxes
                state["pages"][page_key]["source_path"] = str(source)
                save_json(state_path, state)
                export_outputs(state, output_dir, csv_path, args.pad_x, args.pad_y)
                idx += 1
                break
            elif key in (ord("p"), ord("P")):
                state["pages"][page_key]["boxes"] = boxes
                state["pages"][page_key]["source_path"] = str(source)
                save_json(state_path, state)
                export_outputs(state, output_dir, csv_path, args.pad_x, args.pad_y)
                idx = max(0, idx - 1)
                break
            elif key in (ord("q"), ord("Q")):
                state["pages"][page_key]["boxes"] = boxes
                state["pages"][page_key]["source_path"] = str(source)
                save_json(state_path, state)
                cv2.destroyAllWindows()
                export_outputs(state, output_dir, csv_path, args.pad_x, args.pad_y)
                return
            elif key == 27:  # Esc: exit without committing current page's latest state to JSON (existing box edits auto-save on mouse-up though)
                cv2.destroyAllWindows()
                print("Keluar. Box yang telah digambar disimpan otomatis ke state.")
                return

        # Loop redraws current page with boxes loaded from saved state after navigation.
    cv2.destroyAllWindows()
    export_outputs(state, output_dir, csv_path, args.pad_x, args.pad_y)


if __name__ == "__main__":
    main()
