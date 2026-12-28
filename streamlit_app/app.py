"""Streamlit entry point. Reuses the local dashboard without starting its HTTP server."""
import base64
import gc
import logging
import sys
from pathlib import Path

import streamlit as st
import streamlit.components.v1 as components

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
import server as engine

st.set_page_config(page_title="Fundus · Analisis bilateral", layout="wide")
st.markdown("""<style>
[data-testid="stHeader"],[data-testid="stToolbar"],#MainMenu {display:none}
[data-testid="stMainBlockContainer"],.block-container {max-width:none;padding:0}
[data-testid="stAppViewContainer"] {background:#f4f7f8}
[data-testid="stVerticalBlock"] {gap:0}
</style>""", unsafe_allow_html=True)

dashboard = components.declare_component("fundus_a4", path=str(HERE / "bridge"))


@st.cache_resource(show_spinner="Menyiapkan lima checkpoint A4â€¦")
def load_private(repo, revision, _token):
    from private_weights import download
    return download(repo, _token, revision)


try:
    configured = "a4" in st.secrets
except FileNotFoundError:
    configured = False

if configured:
    try:
        settings = st.secrets["a4"]
        engine.FOLDS = load_private(settings["repo_id"], settings["revision"], settings["token"])
    except Exception:
        st.error("Bobot A4 belum siap. Periksa akses baca, versi dan kelima berkas pada repo privat.")
        st.stop()



def source(name):
    return (ROOT / name).read_text(encoding="utf-8")


def handle(req):
    route = req["route"]
    if route in ("/left", "/right"):
        data = (engine.EXAMPLES / (route[1:] + ".jpg")).read_bytes()
        engine.decode(data)
        return {"jpeg": base64.b64encode(data).decode("ascii")}
    if route not in ("/preview", "/analyze"):
        raise ValueError
    data = req["payload"]
    label = data.get("label")
    if label is not None and (type(label) is not int or label not in range(8)):
        raise ValueError
    if data["left"] == data["right"]:
        raise ValueError
    if not engine.LOCK.acquire(blocking=False):
        return {"error": "Model sedang digunakan. Coba lagi sesaat."}
    try:
        images = []
        for side in engine.SIDES:
            if len(data[side]) > 4 * ((engine.LIMIT + 2) // 3):
                raise ValueError
            images.append(engine.decode(base64.b64decode(data[side], validate=True)))
        if route == "/preview":
            import runtime_asl as rt
            preprocess = rt.Preprocessor(rt.Config())
            return {"maps": [engine.encode(preprocess(img)) for img in images]}
        if not all(path.is_file() for path in engine.FOLDS):
            return {"error": "Lengkapi lima checkpoint A4."}
        return engine.analyze(images, label)
    finally:
        gc.collect()
        engine.LOCK.release()


html = source("index.html").split("</title>", 1)[1].split("<header>", 1)[1].split("<script")[0]
html = ("<header>" + html).replace("Gambar diproses di komputer ini.",
                                    "Gambar dikirim ke server Streamlit untuk diproses.")
reply = st.session_state.get("reply", {})
req = dashboard(
    key="fundus", default=None, markup=html, css=source("style.css"), script=source("app.js"),
    status={"count": sum(f.is_file() for f in engine.FOLDS),
            "examples": all((engine.EXAMPLES / (s + ".jpg")).is_file() for s in engine.SIDES)},
    reply=reply,
)
if req and req.get("id") != reply.get("id"):
    try:
        result = handle(req)
    except (ValueError, KeyError, OSError, TypeError):
        result = {"error": "Periksa citra dan kelengkapan berkas bobot A4."}
    except Exception:
        logging.exception("Kesalahan inferensi A4")
        result = {"error": "Pemrosesan gagal. Periksa konfigurasi model."}
    st.session_state.reply = {"id": req["id"], "data": result}
    st.rerun()
