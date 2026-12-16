import platform
from pathlib import Path

import streamlit as st

st.set_page_config(page_title="Lembar | Uji deployment")
st.title("Lembar · Uji deployment")
if (Path(__file__).resolve().parents[1] / "outputs/training/TrOCR/best.pt").exists():
    st.error("Checkpoint terdeteksi. Periksa cabang deployment.")
    st.stop()
st.success("Uji berhasil · Streamlit berjalan tanpa model")
st.write("Kode uji ST-01 · streamlit-test")
st.caption(f"Python {platform.python_version()} · Streamlit {st.__version__}")
st.write("Halaman ini hanya menguji startup dan interaksi. Transkripsi dinonaktifkan.")
if st.button("Uji interaksi", type="primary"):
    st.success("Interaksi berhasil")
