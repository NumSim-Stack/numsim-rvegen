#!/usr/bin/env python3
"""No default of a declared parameter hidden in code.

A default belongs in the parameter's declaration (`optional<T>(name, value)`
or `set_default`), where the reader, the constructor and `rvegen --schema`
share it. This check is a coarse net over include/, src/, apps/ and
python/src/ (.h, .hpp, .cpp): it fails on a fallback for a literal key in

  * a ternary on the call:   handler.contains("k") ? ... : ...
  * a ternary on a wrapper:  given("k") ? ... : ...
  * an if / else:            if (handler.contains("k")) ... else ...
  * a stored result:         bool has = handler.contains("k"); ... has ? ...

unless the key is listed below. It does not see a key held in a variable
(`given(key)`), a fallback written another way, or one behind a helper. The
main fence is the exact list `unset_fields` in tests/schema_cli_test.cpp:
a field without a default that is not listed there fails that test.

The listed keys have no default on purpose: leaving them out means "not
set", and the type decides what that means.

usage: no_constructor_default_check.py <source root>
"""
import pathlib
import re
import sys

ROOTS = ("include/rvegen", "src", "apps", "python/src")
SUFFIXES = (".h", ".hpp", ".cpp")

CALL = re.compile(r'\.contains\(\s*"(\w+)"\s*\)\s*\?')
WRAPPER = re.compile(r'\bgiven\(\s*"(\w+)"\s*\)\s*\?')
IF_CONTAINS = re.compile(r'\bif\s*\([^;{}]*?\.contains\(\s*"(\w+)"\s*\)[^;{}]*?\)')
STORED = re.compile(r'\b(\w+)\s*=\s*[\w.>:-]*\.contains\(\s*"(\w+)"\s*\)\s*;')

VORONOI = "include/rvegen/generators/voronoi_generator_registered.h"
NOT_SET = {
    # A given key selects a mode (own seed, an orientation source, grain-size
    # control with grain_diameter_mean); the defaults of the three grain-size
    # keys (0.3, 0.01, 1000) apply only when grain_diameter_mean is given.
    VORONOI: {"seed", "orientation_seed", "grain_diameter_mean",
              "grain_diameter_sigma", "grain_size_tolerance",
              "grain_size_max_iterations"},
    # mesh_path or its alias stl_path, whichever is given.
    "include/rvegen/inputs/mesh_inclusion_input.h": {"mesh_path"},
    # nz: 0 is outside its range, a 3D run needs it; periodic: follow the
    # generator of the run.
    "include/rvegen/postprocess/statistics_post_process.h": {"nz", "periodic"},
}


def end_of_statement(text: str, at: int) -> int:
    """Index after the statement that starts at `at` (a block or up to ';')."""
    while at < len(text) and text[at].isspace():
        at += 1
    if text.startswith("{", at):
        depth = 0
        for i in range(at, len(text)):
            depth += (text[i] == "{") - (text[i] == "}")
            if depth == 0:
                return i + 1
        return len(text)
    semicolon = text.find(";", at)
    return len(text) if semicolon < 0 else semicolon + 1


def findings(text: str):
    for pattern in (CALL, WRAPPER):
        for m in pattern.finditer(text):
            yield m.start(), m.group(1)
    for m in IF_CONTAINS.finditer(text):
        rest = text[end_of_statement(text, m.end()):].lstrip()
        if rest.startswith("else"):
            yield m.start(), m.group(1)
    for m in STORED.finditer(text):
        after = text[m.end():]
        window = "\n".join(after.splitlines()[:30])
        if re.search(rf'\b{m.group(1)}\s*\?', window):
            yield m.start(), m.group(2)


def main() -> int:
    root = pathlib.Path(sys.argv[1])
    if not (root / ROOTS[0]).is_dir():
        print(f"no_constructor_default_check: no directory {root / ROOTS[0]}")
        return 2
    hits = []
    for sub in ROOTS:
        for path in sorted((root / sub).rglob("*")):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            text = path.read_text(encoding="utf-8")
            for start, key in sorted(set(findings(text))):
                if key in NOT_SET.get(rel, ()):
                    continue
                line = text.count("\n", 0, start) + 1
                hits.append(f'{rel}:{line}: fallback for "{key}" -- declare '
                            "the default with the parameter instead")
    if hits:
        print("\n".join(hits))
        return 1
    print("no fallback of a declared parameter in the code")
    return 0


if __name__ == "__main__":
    sys.exit(main())
