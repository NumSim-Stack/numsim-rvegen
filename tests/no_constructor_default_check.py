#!/usr/bin/env python3
"""No default of a declared parameter hidden in code.

A default belongs in the parameter's declaration (`optional<T>(name, value)`
or `set_default`), where the reader, the constructor and `rvegen --schema`
share it. This check fails on `handler.contains("key") ? ... : ...` for a
key that is not listed below, i.e. on a constructor that carries a fallback
of its own.

The listed keys have no default on purpose: leaving them out means "not
set", which differs from every value (see `unset_fields` in
schema_cli_test.cpp).

usage: no_constructor_default_check.py <source root>
"""
import pathlib
import re
import sys

# A ternary directly on contains("key"), also across lines.
PATTERN = re.compile(r'\.contains\(\s*"(\w+)"\s*\)\s*\?')

NOT_SET = {
    "include/rvegen/generators/voronoi_generator_registered.h":
        {"seed", "grain_diameter_sigma", "grain_size_tolerance",
         "grain_size_max_iterations"},
    "include/rvegen/postprocess/statistics_post_process.h":
        {"nz", "periodic"},
}


def main() -> int:
    root = pathlib.Path(sys.argv[1])
    include = root / "include" / "rvegen"
    if not include.is_dir():
        print(f"no_constructor_default_check: no directory {include}")
        return 2
    hits = []
    for path in sorted(include.rglob("*.h")):
        rel = path.relative_to(root).as_posix()
        text = path.read_text(encoding="utf-8")
        for match in PATTERN.finditer(text):
            key = match.group(1)
            if key in NOT_SET.get(rel, ()):
                continue
            line = text.count("\n", 0, match.start()) + 1
            hits.append(f'{rel}:{line}: contains("{key}") ? ... : ... -- '
                        "declare the default with the parameter instead")
    if hits:
        print("\n".join(hits))
        return 1
    print("no fallback of a declared parameter in the constructors")
    return 0


if __name__ == "__main__":
    sys.exit(main())
