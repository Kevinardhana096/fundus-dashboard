"""Repeat the browser parity check using private fixtures from the original dashboard."""
import argparse
import base64
import json
from pathlib import Path
import threading
import time

import psutil
from playwright.sync_api import sync_playwright

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("images", type=Path, help="OIA-ODIR root")
parser.add_argument("references", type=Path, help="Private reference results")
parser.add_argument("--port", type=int, default=8556)
args = parser.parse_args()
samples = []
server_pid = next(c.pid for c in psutil.net_connections("tcp")
                  if c.status == "LISTEN" and c.laddr.port == args.port and c.pid)
proc = psutil.Process(server_pid)


def monitor():
    while True:
        m = proc.memory_info()
        samples.append((time.monotonic(), m.rss / 2**20))
        time.sleep(.05)


def report(phase, start):
    peak = max(s[1] for s in samples if s[0] >= start)
    print(f"{phase}: {time.monotonic()-start:.2f} s, {peak:.1f} MiB RSS", flush=True)


def check(frame, path, first):
    ref = json.loads(path.read_text(encoding="utf-8"))
    expected = json.loads(path.with_suffix(".branches").read_text(encoding="utf-8"))
    folder = args.images / (ref["group"] + "-site Test Set") / "Images"
    frame.locator("#reset").click()
    for side in ["left", "right"]:
        upload = frame.locator(f"#{side}+input")
        if first and side == "right":
            upload.set_input_files(folder / f"{path.stem}_left.jpg")
            frame.locator("#message").filter(has_text="identik").wait_for()
            assert frame.locator("#predict").is_disabled()
        upload.set_input_files(folder / f"{path.stem}_{side}.jpg")
        frame.locator(f"#{side} img").wait_for()
        frame.locator("#reset:enabled").wait_for()

    start = time.monotonic()
    frame.locator("#predict").click()
    frame.locator("#reset:enabled").wait_for()
    report("Prediksi", start)
    result = frame.locator("#message").evaluate("el=>window.lastReply")
    assert result["scores"] == ref["scores"]
    assert result["branches"] == expected["branches"]
    decisions = ["Positif" if x >= .5 else "Negatif" for x in ref["scores"]]
    assert frame.locator("tbody td:last-child").all_inner_texts() == decisions
    assert frame.locator("#conflict").is_visible() == (
        decisions[0] == "Positif" and decisions.count("Positif") > 1)
    for fold in ["0", "1", "2", "3", "4", "mean"]:
        frame.locator("#fold").select_option(fold)
        assert frame.locator("#branchRows .branchRow").count() == 8

    start = time.monotonic()
    frame.locator("#label").select_option(str("NDGCAHMO".index(ref["cam"])))
    frame.locator("#reset:enabled").wait_for()
    report("LayerCAM", start)
    maps = frame.locator("#maps img").evaluate_all("els=>els.map(e=>e.src)")
    assert len(maps) == 2
    for i, src in enumerate(maps):
        expected_map = path.with_name(f"{path.stem}_{i}.jpg")
        assert base64.b64decode(src.split(",")[1]) == expected_map.read_bytes()


cases = sorted(args.references.glob("[0-9]*.json"))
if not cases:
    raise SystemExit("Tidak ada referensi pengujian.")
threading.Thread(target=monitor, daemon=True).start()
with sync_playwright() as pw:
    browser = pw.chromium.launch(headless=True, channel="chrome")
    page = browser.new_page(viewport={"width": 1340, "height": 960})
    page.set_default_timeout(300000)
    page.add_init_script("""window.addEventListener('message',e=>{
      if(e.data?.type==='streamlit:render') window.lastReply=e.data.args.reply?.data;
    })""")
    page.goto(f"http://127.0.0.1:{args.port}")
    frame = page.frame_locator("iframe").first
    frame.locator("#predict").wait_for()
    for i, case in enumerate(cases):
        check(frame, case, i == 0)
        print(f"{i+1}/{len(cases)} OK", flush=True)
    browser.close()
print(f"Puncak RSS teramati: {max(m for _,m in samples):.1f} MiB")
