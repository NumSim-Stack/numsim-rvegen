#!/usr/bin/env python3
"""No default of a declared parameter hidden in code.

A default belongs in the parameter's declaration (`optional<T>(name, value)`
or `set_default`), where the reader, the constructor and `rvegen --schema`
share it. This check is a coarse net over include/, src/, apps/ and
python/src/ (.h, .hpp, .cpp): it fails on a fallback for a literal key in

  * a ternary on the call:   handler.contains("k") ? ... : ...
                             (also `->contains`, `!handler.contains("k")`)
  * a ternary on a wrapper:  given("k") ? ... : ...
  * an if / else:            if (handler.contains("k")) ... else ...
                             (not when a branch is a `throw`)
  * a stored result:         bool has = handler.contains("k");  or
                             bool has{handler.contains("k")};  used as
                             `has ? ...` or `if (has) ... else ...` later in
                             the same block

Comments are skipped. A key that is listed below is allowed, and an entry
that matches nothing is itself an error. Not seen: a key held in a variable
(`given(key)`), a fallback behind a helper, and the assign-then-override
form (`x = 3; if (h.contains("k")) x = ...`). The main fence is the exact
list `unset_fields` in tests/schema_cli_test.cpp: a field without a default
that is not listed there fails that test.

The listed keys have no default on purpose: leaving them out means "not
set", and the type decides what that means.

usage: no_constructor_default_check.py <source root> | --self-test
"""
import pathlib
import re
import sys

ROOTS = ("include/rvegen", "src", "apps", "python/src")
SUFFIXES = (".h", ".hpp", ".cpp")

NON_CODE = re.compile(
    r'''(?P<literal>(?:u8|[uUL])?R"(?P<delimiter>[^\s()\\]{0,16})\(.*?\)(?P=delimiter)"
        |"(?:\\.|[^"\\\n])*"|(?<!\w)(?:u8|[uUL])?'(?:\\.|[^'\\\n])*')
        |//[^\n]*|/\*.*?\*/''', re.S | re.X)
CONTAINS = re.compile(r'(?:\.|->)contains\(\s*"(\w+)"\s*\)')
CALL = re.compile(CONTAINS.pattern + r'\s*\?')
WRAPPER = re.compile(r'\bgiven\(\s*"(\w+)"\s*\)\s*\?')
IF_START = re.compile(r'\bif\s*\(')
ELSE = re.compile(r'\s*else\b')
THROW = re.compile(r'\s*\{?\s*throw\b')
STORED = re.compile(
    r'\b(\w+)\s*(?:=|\{)\s*!?\s*[\w.>:\[\]()-]*?(?:\.|->)contains'
    r'\(\s*"(\w+)"\s*\)\s*\}?\s*;')

VORONOI = "include/rvegen/generators/voronoi_generator_registered.h"
NOT_SET = {
    # A given key selects a mode (own seed, an orientation source, grain-size
    # control with grain_diameter_mean); the defaults of the three grain-size
    # keys (0.3, 0.01, 1000) apply only when grain_diameter_mean is given.
    VORONOI: {"seed", "orientation_seed", "grain_diameter_mean",
              "grain_diameter_sigma", "grain_size_tolerance",
              "grain_size_max_iterations"},
    # Automatic ply spacing is Lz/n_layers, only known for a concrete cell.
    "include/rvegen/generators/weave_stack.h": {"layer_spacing"},
    # mesh_path or its alias stl_path, whichever is given.
    "include/rvegen/inputs/mesh_inclusion_input.h": {"mesh_path"},
    # nz: 0 is outside its range, a 3D run needs it; periodic: follow the
    # generator of the run.
    "include/rvegen/postprocess/statistics_post_process.h": {"nz", "periodic"},
}


def blank(m: re.Match) -> str:
    return re.sub(r"[^\n]", " ", m.group(0))


def blank_comments(text: str) -> str:
    """Blank comments while preserving literal keys and source offsets."""
    return NON_CODE.sub(
        lambda m: m.group(0) if m.lastgroup == "literal" else blank(m), text)


def end_of_group(text: str, at: int, closing: str) -> int:
    """Index after the closing delimiter of the group that starts at `at`."""
    opening = text[at]
    depth = 1
    for i in range(at + 1, len(text)):
        depth += (text[i] == opening) - (text[i] == closing)
        if depth == 0:
            return i + 1
    return len(text)


def end_of_statement(text: str, at: int) -> int:
    """Index after the statement that starts at `at` (a block or up to ';')."""
    while at < len(text) and text[at].isspace():
        at += 1
    if text.startswith("{", at):
        return end_of_group(text, at, "}")
    semicolon = text.find(";", at)
    return len(text) if semicolon < 0 else semicolon + 1


def has_else(text: str, at: int) -> bool:
    """Whether the if whose condition ends at `at` has an else, and neither
    branch is a throw."""
    other = ELSE.match(text, end_of_statement(text, at))
    return (other is not None and THROW.match(text, at) is None
            and THROW.match(text, other.end()) is None)


def block_after(text: str, at: int) -> str:
    """The rest of the block that encloses `at`."""
    depth = 0
    for i in range(at, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth < 0:
                return text[at:i]
    return text[at:]


def findings(text: str):
    # Keep keys in `text`; use `code` for matching structural delimiters and
    # confirming that a candidate starts outside a literal.
    code = NON_CODE.sub(blank, text)
    for pattern in (CALL, WRAPPER):
        for m in pattern.finditer(text):
            if not code[m.start()].isspace():
                yield m.start(), m.group(1)
    for m in IF_START.finditer(code):
        end = end_of_group(code, m.end() - 1, ")")
        if has_else(code, end):
            for call in CONTAINS.finditer(text, m.end(), end):
                if not code[call.start()].isspace():
                    yield m.start(), call.group(1)
    for m in STORED.finditer(text):
        if code[m.start()].isspace():
            continue
        name, window = m.group(1), block_after(code, m.end())
        if re.search(rf"\b{name}\s*\?", window):
            yield m.start(), m.group(2)
        for u in re.finditer(rf"\bif\s*\(\s*!?\s*{name}\s*\)", window):
            if has_else(window, u.end()):
                yield m.start(), m.group(2)


def self_test() -> int:
    text = r'''
    auto url = "https://example.test/\"/*"; if (h.contains("nested") && ok(x)) {
        use("}");
    } else { fallback(); }
    if (ok(')') && (h.contains("first") || h.contains("second"))) use(); else fallback();
    // if (h.contains("ignored_line")) use(); else fallback();
    /* if (h.contains("ignored_block")) use(); else fallback(); */
    auto raw = R"cfg(if (h.contains("ignored_raw")) { use(); } else { fallback(); })cfg";
    if (h.contains("throwing") && ok(x)) { throw error{}; } else { use(); }
    if (h.contains("without_else") && ok(x)) use();
    auto const present = h.contains("stored");
    if (!present) use(); else fallback();
    auto value = given("wrapper") ? use() : fallback();
    auto value = h.contains("direct") ? use() : fallback();
'''
    expected = [(2, "nested"), (5, "first"), (5, "second"),
                (11, "stored"), (13, "wrapper"), (14, "direct")]
    actual = sorted({(text.count("\n", 0, start) + 1, key)
                     for start, key in findings(blank_comments(text))})
    if actual != expected:
        print(f"no_constructor_default self-test: expected {expected}, got {actual}")
        return 1
    return 0


def main() -> int:
    if sys.argv[1:] == ["--self-test"]:
        return self_test()
    root = pathlib.Path(sys.argv[1])
    if not (root / ROOTS[0]).is_dir():
        print(f"no_constructor_default_check: no directory {root / ROOTS[0]}")
        return 2
    hits, used = [], set()
    for sub in ROOTS:
        for path in sorted((root / sub).rglob("*")):
            if path.suffix not in SUFFIXES or not path.is_file():
                continue
            rel = path.relative_to(root).as_posix()
            raw = path.read_text(encoding="utf-8")
            text = blank_comments(raw)
            for start, key in sorted(set(findings(text))):
                if key in NOT_SET.get(rel, ()):
                    used.add((rel, key))
                    continue
                line = text.count("\n", 0, start) + 1
                hits.append(f'{rel}:{line}: fallback for "{key}" -- declare '
                            "the default with the parameter instead")
    for rel, keys in NOT_SET.items():
        for key in sorted(keys):
            if (rel, key) not in used:
                hits.append(f'{rel}: "{key}" is listed as without default '
                            "but nothing uses it that way; remove the entry")
    if hits:
        print("\n".join(hits))
        return 1
    print("no fallback of a declared parameter in the code")
    return 0


if __name__ == "__main__":
    sys.exit(main())
