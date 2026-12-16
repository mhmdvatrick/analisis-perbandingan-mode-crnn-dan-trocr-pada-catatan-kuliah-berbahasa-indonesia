import hashlib
import base64
import re
from pathlib import Path
import streamlit as st
from inference import Reader, device, image_from, torch
from segment import segment, parse_boxes, preview, read_page

st.set_page_config(page_title="Transkripsi Catatan Kuliah", layout="wide")
st.markdown("""<style>
.block-container {max-width:1120px;padding-top:3.6rem;padding-bottom:3rem}
h1 {font-family:Georgia,serif!important;letter-spacing:-.04em;font-weight:500!important;
font-size:clamp(2rem,4vw,3.15rem)!important;padding:0!important}
.folio {border-top:3px solid #203755;padding-top:10px;display:flex;justify-content:space-between;
font:600 .74rem monospace;letter-spacing:.12em;color:#385476}
[data-testid="stFileUploaderDropzone"] {border:1px dashed #8499ae;background:#f1f4f7}
[data-testid="stImage"] img {background:white}
h3 {font-size:1.16rem!important}
textarea {font-size:1.1rem!important;line-height:1.65!important}
button:focus-visible,textarea:focus-visible {outline:3px solid #19776b!important}
[data-testid="stVerticalBlockBorderWrapper"] {background:white}
</style>""", unsafe_allow_html=True)


@st.cache_resource(show_spinner="Memeriksa dan memuat TrOCR…")
def load(target):
    return Reader(target)


s = st.session_state
s.setdefault("upload_id", 0)
s.setdefault("edit_id", 0)
s.setdefault("target", device())
s.setdefault("fingerprint", None)


def clear():
    s.pop(f"editor_{s.edit_id}", None)
    s.edit_id += 1
    s.update(original=None, duration=None, inference_ms=None, truncated=False, error=None, oom=False, busy=False)


def reset():
    clear()
    s.pop("page_data", None)
    s.upload_id += 1
    s.fingerprint = None


def use_cpu():
    clear()
    s.target = "cpu"


def request():
    if s.original is None:
        s.busy = True
        s.error = None


if "original" not in s:
    clear()

def artwork(markup):
    def embed(match):
        data = base64.b64encode(match.group().encode()).decode()
        return f'<img alt="" src="data:image/svg+xml;base64,{data}">'
    st.html(re.sub(r"<svg\b.*?</svg>", embed, markup, flags=re.S))


st.html(Path(__file__).with_name("paper.css"))
title, about = st.columns([3, 1], vertical_alignment="center")
with title:
    artwork("""<div class="wordmark"><svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 40 40" aria-hidden="true">
    <rect width="40" height="40" rx="12" fill="#193855"/>
    <path d="M8 28Q24 21 24 10C24 1 7 28 17 29Q20 30 26 22Q24 29 32 24" fill="none" stroke="#ffd084" stroke-width="2.4" stroke-linecap="round"/>
    </svg>Lembar<span>Transkripsi tulisan tangan</span></div>""")
with about.popover("Tentang model", icon=":material/info:", width="stretch"):
    st.markdown("**TrOCR · Epoch 14**")
    st.write("TrOCR membaca tulisan tangan berbahasa Indonesia satu baris setiap kali. "
             "Untuk halaman penuh, aplikasi memisahkan baris sebelum membacanya dari atas ke bawah.")
    st.caption("Tulisan rapat atau miring bisa terpotong. Periksa kembali nama, angka dan singkatan.")

artwork(Path(__file__).with_name("cover.html").read_text("utf8"))
mode = st.radio("Jenis gambar", ["Satu baris", "Satu halaman"], horizontal=True, disabled=s.busy,
                label_visibility="collapsed")
full = mode == "Satu halaman"
if full:
    st.caption("Mode percobaan · Simpan suntingan sebelum berpindah mode. Setiap baris diproses terpisah.")
with st.container(border=True, key="paper_upload"):
    file = st.file_uploader("Unggah halaman tegak dengan satu kolom tulisan" if full else
                            "Unggah potongan satu baris tulisan yang jelas dan mendatar",
                            type=["jpg", "jpeg", "png"], key=f"upload_{s.upload_id}", disabled=s.busy,
                            max_upload_size=10)
    st.caption("Unduh suntingan sebelum mengganti gambar." if file else
               "JPG, JPEG atau PNG  ·  Maksimal 10 MB dan 20 megapiksel")

image = None
fingerprint = None
if file is not None:
    try:
        if file.size > 10_000_000:
            raise ValueError()
        data = file.getvalue()
        image = image_from(data, file.name)
        fingerprint = (mode, hashlib.sha256(data).hexdigest())
    except Exception:
        st.error("Pilih gambar JPG atau PNG yang dapat dibuka, maksimal 10 MB dan 20 megapiksel.")
if s.fingerprint != fingerprint:
    clear()
    s.fingerprint = fingerprint
    s.pop("page_data", None)

boxes = []
if full and image is not None:
    if "page_data" not in s:
        with st.spinner("Mendeteksi baris…"):
            s.page_data = segment(image)
    page, detected = s.page_data
    with st.expander("Koreksi batas baris", expanded=not detected):
        st.caption(f"Ukuran halaman {page.width} × {page.height} piksel. Tiap baris berisi posisi kiri atas kanan bawah "
                   "dari sudut kiri atas. Tambah, ubah atau hapus baris lalu tekan Ctrl+Enter. Maksimal 80 baris.")
        spec = st.text_area("Koordinat kotak", value="\n".join(" ".join(map(str, b)) for b in detected),
                            key=f"boxes_{s.edit_id}", disabled=s.busy or s.original is not None)
    try:
        boxes = parse_boxes(spec, page.size)
    except ValueError:
        st.error("Periksa empat angka tiap kotak dan batas halaman.")
    if not boxes:
        st.warning("Belum ada kotak valid. Isi koordinat atau coba gambar yang lebih jelas.")

from download import ensure_checkpoint


@st.cache_resource(show_spinner=False)
def prepare():
    ensure_checkpoint()
    return True


try:
    with st.spinner("ST-02 · Mengunduh dan memverifikasi model 1,34 GB…"):
        prepare()
except Exception as exc:
    status = getattr(exc, "code", type(exc).__name__)
    st.error(f"ST-02 · Unduhan atau verifikasi checkpoint gagal ({status}).")
    if st.button("Ulangi unduhan"):
        st.rerun()
    st.stop()

reader = None
label = "GPU (CUDA)" if s.target == "cuda" else "CPU"
try:
    reader = load(s.target)
except torch.cuda.OutOfMemoryError:
    s.oom = True
except FileNotFoundError:
    st.error("Model penelitian belum tersedia. Lengkapi unduhan model.")
except Exception as exc:
    st.error("Versi model tidak sesuai. Periksa paket model penelitian.")
    st.caption(type(exc).__name__)
if not reader and not s.oom:
    s.busy = False
    st.caption("ST-02 · Unduhan selesai. Periksa pemuatan model dan memori server.")
    st.button("Coba muat lagi")
elif reader and not s.oom:
    st.badge(f"TrOCR siap · {label}", icon=":material/check_circle:", color="green")

def restore(key):
    s[key] = s.original


left, right = st.columns(2, gap="medium")
with left, st.container(border=True, key="paper_source"):
    reviewing = full and s.original is not None and bool(boxes)
    st.subheader("Baca per baris" if reviewing else
                 f"Periksa {len(boxes)} baris" if full and image else "Gambar asli")
    if image is not None:
        if reviewing:
            index = 1
            if len(boxes) > 1:
                index = st.slider("Pilih baris", 1, len(boxes), key=f"line_{s.edit_id}")
            st.image(page.crop(boxes[index-1]), width="stretch")
            st.caption(f"Bacaan asli model · Baris {index}")
            st.text(s.original.split("\n")[index-1] or "Tidak terbaca")
            with st.expander("Lihat seluruh halaman"):
                st.image(preview(page, boxes), width="stretch")
        else:
            with st.container(key="reading" if s.busy else "preview"):
                st.image(preview(page, boxes) if full else image, width="stretch")
        if full and not reviewing:
            with st.expander("Gambar asli"):
                st.image(image, width="stretch")
        elif not full and s.original is not None:
            zoom = st.toggle("Perbesar tulisan", key=f"zoom_{s.edit_id}")
            if zoom and image.width > 1:
                x = st.slider("Geser ke kanan", 0, 100, key=f"pos_{s.edit_id}")
                start = (image.width // 2) * x // 100
                st.image(image.crop((start, 0, start + (image.width+1)//2, image.height)), width="stretch")
    else:
        st.html("""<div class="paper-empty">
        <svg aria-hidden="true" viewBox="0 0 160 36"><path pathLength="1"
        d="M3 25 C25 23 32 -8 26 7 S7 36 27 23 Q37 12 32 24 Q39 14 41 24 C50 30 68 1 58 6 S43 36 63 22 Q72 14 69 25 L80 19 M91 25 Q105 3 98 24 Q108 14 109 24 C123 26 133 1 125 8 S114 30 130 22 Q138 15 137 24 L155 20"/></svg>
        Pratinjau akan muncul setelah Anda memilih gambar.</div>""")
    st.button("Transkripsikan", type="primary", width="stretch", on_click=request,
              disabled=not reader or image is None or (full and not boxes) or s.busy or s.oom or s.original is not None)
if s.busy:
    with right, st.container(border=True, key="paper_wait"):
        st.subheader("Hasil transkripsi")
        st.html("""<div class="paper-empty" role="status">
        <div class="ink-lines"><i></i><i></i><i></i></div>Membaca tulisan tangan…</div>""")
        try:
            if full:
                bar = st.progress(0)
                def report(i, total):
                    bar.progress((i-1)/total, text=f"Membaca baris {i} dari {total}")
                result = read_page(reader, page, boxes, report)
            else:
                result = reader.read(image)
            s.original, s.duration, s.truncated, s.inference_ms = result
        except torch.cuda.OutOfMemoryError:
            s.oom = True
        except Exception as exc:
            s.error = type(exc).__name__
        finally:
            s.busy = False
    st.rerun()

with right, st.container(border=True, key="paper_result"):
    st.subheader("Hasil transkripsi")
    if s.oom:
        st.warning("Memori GPU habis. Pemrosesan dengan CPU dapat memakan waktu lebih lama.")
        st.button("Muat ulang di CPU", on_click=use_cpu)
    elif s.error:
        st.error(f"Transkripsi gagal ({s.error}). Tekan Transkripsikan untuk mencoba lagi.")
    if s.original is not None:
        if not s.original.strip():
            st.warning("Teks belum terbaca. Coba potongan yang lebih jelas.")
        if s.truncated:
            st.warning(f"Periksa baris kosong atau terpotong: {s.truncated}" if full else
                       "Hasil mungkin terpotong. Pecah baris menjadi potongan lebih pendek.")
        st.caption("Sunting langsung di bawah. Tekan Ctrl+Enter sebelum mengunduh.")
        key = f"editor_{s.edit_id}"
        edited = st.text_area("Sunting teks", value=s.original, key=key, height=460 if full else 150)
        if edited != s.original:
            st.button("Pulihkan teks asli", icon=":material/undo:", on_click=restore, args=(key,))
        with st.expander("Lihat teks asli model"):
            st.code(s.original, language=None, wrap_lines=True)
        st.download_button("Unduh TXT", edited.encode("utf-8"), "transkripsi.txt",
                           mime="text/plain;charset=utf-8", disabled=not edited.strip(),
                           width="stretch", icon=":material/download:", on_click="ignore")
    else:
        st.html("""<div class="paper-empty"><div class="type-sample">Aa</div>
        Teks akan muncul di sini setelah diproses.</div>""")
        st.caption("Sunting hasilnya, lalu unduh sebagai TXT.")
st.button("Mulai ulang", icon=":material/restart_alt:", on_click=reset, disabled=s.busy)
st.caption("Gambar diproses di server aplikasi. Gunakan catatan yang diizinkan dan hindari data pribadi.")
