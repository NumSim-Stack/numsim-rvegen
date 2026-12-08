#!/usr/bin/env python3
"""Fail if what the README embeds from the rvegen executable drifted.

README.md carries, between marker pairs, the output of
  * `rvegen --list-types`          <!-- BEGIN list-types --> ... END
  * `rvegen --schema only_inside`  <!-- BEGIN schema-sample --> ... END
                                   (inside a ```json fence)
and must name every `type` string the schema prints. To refresh the blocks:

    tests/readme_types_check.py --rvegen build/rvegen --readme README.md --update
"""
import argparse
import json
import subprocess
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--rvegen", required=True)
ap.add_argument("--readme", required=True)
ap.add_argument("--update", action="store_true")
a = ap.parse_args()


def output(*args: str) -> str:
    return subprocess.run([a.rvegen, *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def fenced(text: str) -> str:
    return f"```json\n{text}\n```"


BLOCKS = [  # name, rvegen arguments, how the block is written
    ("list-types", ("--list-types",), str),
    ("schema-sample", ("--schema", "only_inside"), fenced),
]

readme = Path(a.readme)
text = readme.read_text()
stale = []
for name, args, wrap in BLOCKS:
    begin, end = f"<!-- BEGIN {name} -->", f"<!-- END {name} -->"
    if begin not in text or end not in text:
        sys.exit(f"{readme}: missing {begin} / {end} markers")
    head, rest = text.split(begin, 1)
    body, tail = rest.split(end, 1)
    expected = wrap(output(*args))
    if body.strip() != expected:
        if a.update:
            text = f"{head}{begin}\n{expected}\n{end}{tail}"
        else:
            stale.append(name)
changed = a.update and text != readme.read_text()
if changed:
    readme.write_text(text)
    stale = []

# Every kind of "type" the schema prints is documented, in backticks.
kinds = {f["type"] for types in json.loads(output("--schema")).values()
         for params in types.values() for f in params.values()}
undocumented = sorted(k for k in kinds if f"`{k}`" not in text)

if a.update:
    print("README updated" if changed else "README unchanged")
if stale:
    print("README blocks are stale: " + ", ".join(stale))
if undocumented:
    print("README does not document the schema kinds: " + ", ".join(undocumented))
if stale or undocumented:
    if stale and not a.update:
        print("Run tests/readme_types_check.py --update to refresh the blocks.")
    if undocumented:
        print("Describe the kinds in the README by hand (--update cannot).")
    sys.exit(1)
if not a.update:
    print("README type catalogue and schema sample are up to date")
