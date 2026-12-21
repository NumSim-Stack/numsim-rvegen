#!/usr/bin/env python3
"""The three.js viewer in a real browser, without network (#132).

Writes a mixed 3D RVE (spheres, boxes) and a fibre RVE (merged tube
meshes) as three.js pages, opens them in headless Chrome/Chromium with
every host name unresolvable, and checks:

  * a page written with "three_js": "embed" renders: the page script marks
    <body data-rvegen="rendered N"> with N the number of shapes the page
    holds, and its screenshot is not an empty scene (many colours,
    background well under 95 %);
  * a page written with the default "cdn" says that it needs network
    access instead of showing an empty scene (<body data-rvegen="no-three">);
  * with WebGL switched off, the embedded page reports that the viewer
    failed (<body data-rvegen="error">).

Exits 0 with a "skip" line when no browser is found.
"""

from __future__ import annotations

import argparse
import html
import json
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

OFFLINE = "--host-resolver-rules=MAP * ~NOTFOUND"


def find_browser(explicit: str | None) -> str | None:
    if explicit:
        return explicit if explicit != "none" else None
    for name in ("google-chrome", "chromium", "chromium-browser", "chrome"):
        if path := shutil.which(name):
            return path
    return None


def chrome(browser: str, page: Path, *extra: str, timeout: int = 180) -> str:
    with tempfile.TemporaryDirectory(prefix="rvegen-three-js-check-") as profile:
        cmd = [browser, "--headless=new", "--no-first-run", "--hide-scrollbars",
               f"--user-data-dir={profile}", OFFLINE,
               "--enable-unsafe-swiftshader", "--use-angle=swiftshader",
               "--window-size=800,600", "--virtual-time-budget=15000",
               *extra, page.resolve().as_uri()]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
        if p.returncode != 0 and "--no-sandbox" not in extra:
            # Containers without user namespaces need it.
            return chrome(browser, page, *extra, "--no-sandbox", timeout=timeout)
        return p.stdout


def body_state(browser: str, page: Path, *extra: str) -> str:
    dom = chrome(browser, page, "--dump-dom", *extra)
    m = re.search(r'<body[^>]*data-rvegen="([^"]*)"', dom)
    return m.group(1) if m else ""


def have_pil() -> bool:
    try:
        import PIL  # noqa: F401
    except ImportError:
        return False
    return True


def blank_reason(png: Path) -> str | None:
    from PIL import Image
    with Image.open(png) as im:
        rgb = im.convert("RGB")
        colours = rgb.getcolors(rgb.size[0] * rgb.size[1]) or []
    total = sum(n for n, _ in colours)
    top = max((n for n, _ in colours), default=0)
    if len(colours) < 1000:
        return f"{len(colours)} distinct colours"
    if total and top / total > 0.95:
        return f"{100 * top / total:.1f} % one colour"
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--rvegen", required=True)
    ap.add_argument("--examples", required=True, type=Path)
    ap.add_argument("--browser")
    ap.add_argument("--work", type=Path)
    a = ap.parse_args()

    browser = find_browser(a.browser)
    if not browser:
        print("three_js_page_check: skip (no headless Chrome/Chromium)")
        return 0

    work = a.work or Path(tempfile.mkdtemp(prefix="rvegen-three-js-"))
    work.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    license_text = (a.examples.parent / "external/three/LICENSE").read_text()
    for example in ("mixed_3d", "fibres_3d"):
        config = json.loads((a.examples / f"{example}.json").read_text())
        config["postprocess"] = [
            {"type": "three_js", "output_path": f"{example}-embed.html", "three_js": "embed"},
            {"type": "three_js", "output_path": f"{example}-cdn.html"},
            {"type": "geometry_model", "output_path": f"{example}-model.json"},
            {"type": "geometry_view", "output_path": f"{example}-model.html", "model_path": f"{example}-model.json"},
        ]
        cfg = work / f"{example}.json"
        cfg.write_text(json.dumps(config))
        p = subprocess.run([a.rvegen, str(cfg)], cwd=work, capture_output=True, text=True,
                           timeout=300)
        if p.returncode != 0:
            errors.append(f"{example}: rvegen failed: {p.stderr.strip()[-300:]}")
            continue

        embed = work / f"{example}-embed.html"
        model = json.loads((work / f"{example}-model.json").read_text())
        if model.get("format") != "rvegen-geometry-model" or model.get("version") != 1:
            errors.append(f"{example}: geometry model format is wrong")
        if len({entity["id"] for entity in model["entities"]}) != len(model["entities"]):
            errors.append(f"{example}: geometry IDs are not unique")
        model_page = work / f"{example}-model.html"
        for page in (embed, model_page):
            notice = re.search(r'<template id="three-js-license"><pre>(.*?)</pre></template>',
                               page.read_text(), re.S)
            if not notice or html.unescape(notice[1]) != license_text:
                errors.append(f"{page.name}: complete accompanying three.js license missing")
        if body_state(browser, model_page) != f"rendered {len(model['entities'])}":
            errors.append(f"{example}: shared viewer did not render the model offline")
        control_page = work / f"{example}-controls.html"
        first_id = model["entities"][0]["id"]
        phase_id = model["entities"][0]["phase_id"]
        exercise = ("<script>window.addEventListener('load', () => { try { "
                    f"const v = window.rvegenViewer; v.setVisible({first_id}, false); "
                    f"v.setVisible({first_id}, true); v.setPhaseVisible({json.dumps(phase_id)}, false); "
                    f"v.setPhaseVisible({json.dumps(phase_id)}, true); v.setSelected({first_id}); "
                    "v.setSelected(null); document.body.dataset.controls = 'ok'; } catch (e) { "
                    "document.body.dataset.controls = e.message; } });</script>")
        control_page.write_text(model_page.read_text().replace("</body>", exercise + "</body>"))
        if 'data-controls="ok"' not in chrome(browser, control_page, "--dump-dom"):
            errors.append(f"{example}: shared viewer controls failed")
        if "unpkg.com/three" in embed.read_text():
            errors.append(f"{example}: the embedded page still loads three.js from unpkg.com")
        # What the page holds: the instances and the shapes merged into meshes.
        text = embed.read_text()
        expected = sum(int(c) for c in re.findall(r"^const \w+ = \{ count: (\d+),", text, re.M))
        if m := re.search(r"^const meshed = (\d+);", text, re.M):
            expected += int(m.group(1))
        state = body_state(browser, embed)
        m = re.fullmatch(r"rendered (\d+)", state)
        if not m or int(m.group(1)) == 0 or int(m.group(1)) != expected:
            errors.append(f"{example}: the embedded page did not render its {expected} shapes "
                          f"offline (state '{state}')")
        png = work / f"{example}-embed.png"
        chrome(browser, embed, f"--screenshot={png}")
        if not png.is_file():
            errors.append(f"{example}: no screenshot")
        elif not have_pil():
            print("three_js_page_check: screenshot not checked (no PIL)")
        elif reason := blank_reason(png):
            errors.append(f"{example}: the embedded page's screenshot is an empty scene ({reason})")

        state = body_state(browser, work / f"{example}-cdn.html")
        if state != "no-three":
            errors.append(f"{example}: offline, the cdn page does not say it needs the network "
                          f"(state '{state}')")
        # Without WebGL the page says that the viewer failed.
        state = body_state(browser, embed, "--disable-3d-apis")
        if state != "error":
            errors.append(f"{example}: without WebGL the page does not report the failure "
                          f"(state '{state}')")
        print(f"three_js_page_check: {example} checked")

    for e in errors:
        print("FAIL:", e)
    if not errors:
        print("three_js_page_check: OK")
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
