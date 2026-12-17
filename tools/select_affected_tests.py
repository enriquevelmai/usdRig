#!/usr/bin/env python3
"""Map a source path to the CTest targets that link it.

Reads the root CMakeLists.txt plus the four rigExec layer source files it
includes (no configure, no compiler). Prints the
libraries, executables, and ctest names a change would rebuild. The
ctest line uses the labels from cmake/TestLabels.cmake: usd-free when
every direct executable is free of OpenUSD, otherwise the project
libraries the change sits in. bin/test_changed.sh --run executes that
line. This script is not wired into CI.

Limitations are printed with --explain. Schedule/cone variants that
rigexec_add_graph_test() adds are synthesized. Tests registered from
example-fixture lists are named but not expanded (those lists live in
tests/exampleFixtures.cmake). A test whose command is `cmake -P script.cmake`
has no executable: changing that script, a CMake file it references, or an
input of the producer target it consumes selects the test by name and that
producer target instead of every executable; a module the root list
include()s selects every executable as well. Selection follows PUBLIC and
INTERFACE links. A PRIVATE dependency does not pull in the dependents of the
library that links it. An OBJECT library is the exception: its sources
are compiled into every target that composes it (by a link at any
visibility or by $<TARGET_OBJECTS:...>), so they are attributed to
those targets as well: a rigExec layer source names its layer target and
still selects through the rigExec label tier. --self-test checks this rule
against synthetic CMake text and this repository's imaging inventory.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import defaultdict

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
CMAKE = os.path.join(ROOT, "CMakeLists.txt")

# The per-layer source lists the root list includes for the rigExec layers.
# The selector parses their text beside the root list so a source keeps its
# attribution to its layer target. No other included file is parsed: the
# mover, label and fixture modules declare sources inside functions and
# loops, which the text parser would read as top-level.
LAYER_CMAKE = (
    "cmake/rigExecCompileSources.cmake",
    "cmake/rigExecEvalSources.cmake",
    "cmake/rigExecScheduleSources.cmake",
    "cmake/rigExecVerifySources.cmake",
)

# Imported OpenUSD targets. A test that reaches one of these
# cannot be built or run without the USD prefix.
PXR_LIBS = {
    "arch", "tf", "gf", "vt", "sdf", "ts", "usd", "usdGeom",
    "plug", "work", "hd",
    "usdImaging", "usdUtils", "hio", "sdr", "js", "garch", "glf", "hf",
    "hdSt", "hgi", "trace",
}

# Project libraries whose PUBLIC interface does not pull pxr, from the
# target_link_libraries edges in CMakeLists.txt. Recomputed after parse
# when the file says otherwise.
USD_FREE_SEEDS = {"rigExecGraph", "rigExecOpCore", "rigExecBinary", "rigExecRuntime",
                  "rigExecLzma", "rigExecFlatBuffers"}

SCRIPT_TEST_BUILD_TARGETS = {
    "testRigExecInstallStaging": ["rigexecSdkManifests"],
    "testRigExecExactFpFragment": ["rigexecSdkManifests"],
}


_PATH_REF = re.compile(
    r"\$\{(SOURCE_DIR|SOURCE_ROOT|CMAKE_SOURCE_DIR|CMAKE_CURRENT_SOURCE_DIR|"
    r"CMAKE_CURRENT_LIST_DIR|CMAKE_CURRENT_FUNCTION_LIST_DIR)\}/([A-Za-z0-9_.\-/]+)")
_OWNER_DIR_VARS = {"CMAKE_CURRENT_LIST_DIR", "CMAKE_CURRENT_FUNCTION_LIST_DIR"}
_INCLUDE = re.compile(r"^[ \t]*include\([ \t]*(\"?)([^)\s\"]+)\1[ \t]*\)", re.M)


def _repo_cmake_text(rel: str) -> str:
    path = os.path.join(ROOT, rel)
    if not os.path.isfile(path):
        return ""
    with open(path, "r", encoding="utf-8") as fh:
        return strip_comments(fh.read())


def _resolve_cmake_ref(var: str, tail: str, owner_rel: str) -> str:
    base = os.path.dirname(owner_rel) if var in _OWNER_DIR_VARS else ""
    rel = os.path.normpath(os.path.join(base, tail))
    if os.path.isfile(os.path.join(ROOT, rel)):
        return rel
    listfile = os.path.normpath(os.path.join(rel, "CMakeLists.txt"))
    if os.path.isfile(os.path.join(ROOT, listfile)):
        return listfile
    return ""


def _cmake_refs(text: str, owner_rel: str) -> set[str]:
    refs = set()
    for var, tail in _PATH_REF.findall(text):
        ref = _resolve_cmake_ref(var, tail, owner_rel)
        if ref and ref != "CMakeLists.txt":
            refs.add(ref)
    return refs


def cmake_file_closure(roots: set[str]) -> set[str]:
    seen = set()
    stack = list(roots)
    while stack:
        rel = stack.pop()
        if not rel.endswith(".cmake"):
            continue
        for ref in _cmake_refs(_repo_cmake_text(rel), rel):
            if ref not in seen:
                seen.add(ref)
                stack.append(ref)
    return seen


def custom_target_inputs(target: str) -> set[str]:
    candidates = ["CMakeLists.txt"] + sorted(
        os.path.join("cmake", fn)
        for fn in os.listdir(os.path.join(ROOT, "cmake"))
        if fn.endswith(".cmake"))
    declares = re.compile(r"add_custom_target\(\s*" + re.escape(target) + r"\b")
    found = set()
    for rel in candidates:
        rel = os.path.normpath(rel)
        text = _repo_cmake_text(rel)
        if not declares.search(text):
            continue
        for name, args in iter_commands(text):
            if name == "add_custom_command":
                found |= _cmake_refs(" ".join(args), rel)
    return found | cmake_file_closure(found)


def configure_modules() -> set[str]:
    seen = set()
    stack = ["CMakeLists.txt"]
    while stack:
        rel = stack.pop()
        for _, arg in _INCLUDE.findall(_repo_cmake_text(rel)):
            match = _PATH_REF.fullmatch(arg)
            ref = (_resolve_cmake_ref(match.group(1), match.group(2), rel)
                   if match else _resolve_cmake_ref("", arg, rel))
            if ref and ref not in seen:
                seen.add(ref)
                stack.append(ref)
    return seen


def script_test_contributors(tests: list[dict]) -> dict:
    contributors = defaultdict(list)
    for test in tests:
        script = test.get("script")
        if not script:
            continue
        refs = cmake_file_closure({script})
        for target in SCRIPT_TEST_BUILD_TARGETS.get(test["name"], []):
            refs |= custom_target_inputs(target)
        refs.discard(script)
        for ref in sorted(refs):
            if test["name"] not in contributors[ref]:
                contributors[ref].append(test["name"])
    return contributors


def parse_cmake_files() -> dict:
    """Parse the root list and the rigExec layer files, then merge.

    Each file is parsed on its own: the root list's text ends in commands
    the paren-balanced scanner does not resume past, so appending the
    layer files would drop them.
    """
    merged = {"libraries": {}, "executables": {}, "tests": []}
    paths = [CMAKE] + [os.path.join(ROOT, rel) for rel in LAYER_CMAKE]
    seen_tests = set()
    for path in paths:
        if not os.path.exists(path):
            continue
        with open(path, "r", encoding="utf-8") as fh:
            model = parse(fh.read())
        merged["libraries"].update(model["libraries"])
        merged["executables"].update(model["executables"])
        for test in model["tests"]:
            if test["name"] in seen_tests:
                continue
            seen_tests.add(test["name"])
            merged["tests"].append(test)
    return merged


def strip_comments(text: str) -> str:
    out = []
    i = 0
    n = len(text)
    in_str = False
    while i < n:
        c = text[i]
        if in_str:
            out.append(c)
            if c == '"' and text[i - 1] != "\\":
                in_str = False
            i += 1
            continue
        if c == '"':
            in_str = True
            out.append(c)
            i += 1
            continue
        if c == "#":
            while i < n and text[i] != "\n":
                i += 1
            continue
        out.append(c)
        i += 1
    return "".join(out)


def split_args(body: str) -> list[str]:
    args = []
    cur = []
    depth = 0
    in_str = False
    escaped = False
    for c in body:
        if in_str:
            cur.append(c)
            if escaped:
                escaped = False
            elif c == "\\":
                escaped = True
            elif c == '"':
                in_str = False
            continue
        if c == '"':
            in_str = True
            cur.append(c)
            continue
        if c in "([{":
            depth += 1
            cur.append(c)
            continue
        if c in ")]}":
            depth = max(0, depth - 1)
            cur.append(c)
            continue
        if c.isspace() and depth == 0:
            token = "".join(cur).strip()
            if token:
                args.append(token)
            cur = []
            continue
        cur.append(c)
    token = "".join(cur).strip()
    if token:
        args.append(token)
    return args


def iter_commands(text: str):
    """Yield (name, args) for top-level-looking commands, paren-balanced."""
    i = 0
    n = len(text)
    ident = re.compile(r"[A-Za-z_][A-Za-z0-9_]*")
    while True:
        m = ident.search(text, i)
        if not m:
            return
        j = m.end()
        while j < n and text[j].isspace():
            j += 1
        if j >= n or text[j] != "(":
            i = m.end()
            continue
        depth = 0
        k = j
        in_str = False
        while k < n:
            c = text[k]
            if in_str:
                if c == "\\":
                    k += 1
                elif c == '"':
                    in_str = False
            elif c == '"':
                in_str = True
            elif c == "(":
                depth += 1
            elif c == ")":
                depth -= 1
                if depth == 0:
                    yield m.group(0), split_args(text[j + 1 : k])
                    i = k + 1
                    break
            k += 1
        else:
            return


def expand_foreach(text: str) -> str:
    """Expand foreach(var literals) and foreach(var IN ITEMS literals)."""
    pattern = re.compile(
        r"foreach\s*\(\s*([A-Za-z_][A-Za-z0-9_]*)\s+(IN\s+ITEMS\s+)?(.*?)\)\s*(.*?)\s*endforeach\s*\(\s*\)",
        re.DOTALL,
    )

    def repl(match: re.Match) -> str:
        var = match.group(1)
        items_kw = match.group(2)
        raw_items = match.group(3)
        body = match.group(4)
        if "IN LISTS" in raw_items or (items_kw is None and "IN " in raw_items.split()[:1]):
            return match.group(0)
        if "IN LISTS" in match.group(0)[: match.group(0).find(")")]:
            return match.group(0)
        items = split_args(raw_items)
        if any(tok in {"IN", "LISTS", "RANGE"} for tok in items):
            return match.group(0)
        chunks = []
        for item in items:
            chunks.append(body.replace("${" + var + "}", item))
        return "\n".join(chunks)

    prev = None
    cur = text
    # Innermost first: keep going while a foreach remains that we can expand.
    for _ in range(8):
        nxt = pattern.sub(repl, cur)
        if nxt == cur:
            break
        cur = nxt
    return cur


def synthesize_graph_tests(text: str) -> str:
    """Append the tests rigexec_add_graph_test() registers."""
    extra = []
    for m in re.finditer(
        r"rigexec_add_graph_test\s*\(\s*([A-Za-z0-9_]+)([^)]*)\)", text
    ):
        name = m.group(1)
        flags = m.group(2)
        cone = "CONE_VERIFY" in flags
        separate = "SEPARATE_PARALLEL" in flags
        if separate:
            extra.append(f'add_test(NAME {name}Graph_parallel COMMAND {name})')
        extra.append(f'add_test(NAME {name}Graph_serial COMMAND {name})')
        if cone:
            for schedule in ("serial", "parallel"):
                extra.append(
                    f'add_test(NAME {name}Cones_{schedule} COMMAND {name})'
                )
                extra.append(
                    f'add_test(NAME {name}Cones_grain0_{schedule} COMMAND {name})'
                )
    return text + "\n" + "\n".join(extra) + "\n"


def extract_link_names(token: str) -> list[str]:
    """Library names on a link line, including generator expressions."""
    token = token.strip('"')
    if token in {"PUBLIC", "PRIVATE", "INTERFACE"}:
        return []
    if token.startswith("$"):
        skip = {
            "STREQUAL", "TARGET_PROPERTY", "TYPE", "EXECUTABLE", "LINK_LIBRARY",
            "WHOLE_ARCHIVE", "BUILD_INTERFACE", "INSTALL_INTERFACE", "LINK_ONLY",
            "AND", "OR", "NOT", "BOOL", "IF", "PLATFORM_ID",
        }
        return [n for n in re.findall(r"[A-Za-z_][A-Za-z0-9_]*", token) if n not in skip]
    if token.startswith("-"):
        return []
    return [token]


OBJECT_REF = re.compile(r"\$<TARGET_OBJECTS:([A-Za-z_][A-Za-z0-9_]*)>")


def object_refs(args: list[str]) -> list[str]:
    """Object libraries named by $<TARGET_OBJECTS:...> source arguments."""
    refs = []
    for arg in args:
        if arg.startswith("$"):
            refs.extend(m.group(1) for m in OBJECT_REF.finditer(arg))
    return refs


def parse(cmake_text: str) -> dict:
    text = synthesize_graph_tests(expand_foreach(strip_comments(cmake_text)))
    libraries = {}  # name -> {sources, links, link_vis, kind}
    executables = {}  # name -> {sources, links, link_vis}
    tests = []  # {name, command, executable}

    source_vars = {}  # variable -> library whose SOURCES it was read from

    def borrowed_sources(args: list[str]) -> list[str]:
        """Sources of the libraries whose SOURCES a ${var} argument holds."""
        borrowed = []
        for arg in args:
            m = re.fullmatch(r"\$\{([A-Za-z0-9_]+)\}", arg)
            if m and source_vars.get(m.group(1)) in libraries:
                borrowed.extend(libraries[source_vars[m.group(1)]]["sources"])
        return borrowed

    current_kind = None
    for name, args in iter_commands(text):
        if name == "add_library" and args:
            lib = args[0]
            kind = "STATIC"
            rest = args[1:]
            if rest and rest[0] in {"STATIC", "SHARED", "INTERFACE", "OBJECT", "MODULE"}:
                kind = rest[0]
                rest = rest[1:]
            sources = [a for a in rest if not a.startswith("$")]
            sources += borrowed_sources(rest)
            objects = object_refs(rest)
            libraries[lib] = {"kind": kind, "sources": sources, "objects": objects,
                              "links": [], "link_vis": {}}
        elif name == "rigexec_add_op_library" and args:
            # A STATIC op library over its SOURCES, linking the op core and
            # its USES_TYPE_LIBRARIES publicly.
            fields = defaultdict(list)
            field = None
            for arg in args[1:]:
                if arg in {"SOURCES", "USES_TYPE_LIBRARIES"}:
                    field = arg
                elif field:
                    fields[field].append(arg)
            links = ["rigExecOpCore"] + fields["USES_TYPE_LIBRARIES"]
            libraries[args[0]] = {
                "kind": "STATIC", "sources": fields["SOURCES"], "objects": [],
                "links": links, "link_vis": {l: "PUBLIC" for l in links}}
        elif name == "get_target_property" and len(args) == 3 \
                and args[2] == "SOURCES":
            source_vars[args[0]] = args[1]
        elif name == "add_executable" and args:
            exe = args[0]
            sources = [a for a in args[1:] if not a.startswith("$")]
            sources += borrowed_sources(args[1:])
            objects = object_refs(args[1:])
            executables[exe] = {"sources": sources, "objects": objects,
                                "links": [], "link_vis": {}}
        elif name == "rigexec_add_mover" and "BUILTIN" in args:
            # The module helper compiles its pure definition into both hosts;
            # only the native host compiles its USD adapter. Schema defaults
            # feed both through generated headers.
            keywords = {"BUILTIN", "NO_INSTALL", "DEFINITION", "TYPE", "KERNEL",
                        "USD_ADAPTER", "FACTORY", "SCHEMA", "SCHEMA_TYPE",
                        "PLUGIN_ROOT", "LIBRARIES", "KERNEL_LIBRARIES", "SCHEMA_DEPENDS"}
            fields = defaultdict(list)
            field = None
            for arg in args[1:]:
                if arg in keywords:
                    field = arg
                elif field:
                    fields[field].append(arg)
            shared = fields["DEFINITION"] + fields["KERNEL"] + fields["SCHEMA"] + fields["SCHEMA_DEPENDS"]
            for target in ("rigExec", "rigExecRuntime"):
                if target in libraries:
                    libraries[target]["sources"].extend(shared)
            if "rigExec" in libraries:
                libraries["rigExec"]["sources"].extend(fields["USD_ADAPTER"])
        elif name == "target_link_libraries" and len(args) >= 2:
            target = args[0]
            vis = "PUBLIC"
            named = []
            visibility = {}
            for arg in args[1:]:
                if arg in {"PUBLIC", "PRIVATE", "INTERFACE"}:
                    vis = arg
                    continue
                for libname in extract_link_names(arg):
                    named.append(libname)
                    # PUBLIC wins when a later private link repeats the name.
                    previous = visibility.get(libname)
                    if previous != "PUBLIC":
                        visibility[libname] = vis
            bucket = libraries.get(target) or executables.get(target)
            if bucket is not None:
                bucket["links"].extend(named)
                bucket["link_vis"].update(visibility)
        elif name in ("add_test", "rigexec_add_test"):
            if "NAME" in args and "COMMAND" in args:
                tname = args[args.index("NAME") + 1]
                command = args[args.index("COMMAND") + 1 :]
            elif args:
                tname = args[0]
                command = args[1:]
            else:
                continue
            exe = command[0] if command else ""
            exe = exe.strip('"')
            # $<TARGET_FILE:foo> and ${name} already expanded when literal.
            gen = re.search(r"TARGET_FILE:([A-Za-z0-9_]+)", exe)
            if gen:
                exe = gen.group(1)
            if exe in {"${CMAKE_COMMAND}", "cmake"} or exe.endswith(".cmake"):
                exe = ""
            script = ""
            if "-P" in command:
                idx = command.index("-P")
                if idx + 1 < len(command):
                    script = command[idx + 1].strip('"')
                    for var in ("${CMAKE_CURRENT_SOURCE_DIR}/",
                                "${CMAKE_CURRENT_LIST_DIR}/"):
                        script = script.replace(var, "")
                    script = os.path.normpath(script) if script else ""
            tests.append({"name": tname, "executable": exe,
                          "script": script, "command": command})

    deduped = []
    seen_tests = set()
    for test in tests:
        if test["name"] in seen_tests:
            continue
        seen_tests.add(test["name"])
        deduped.append(test)
    return {"libraries": libraries, "executables": executables, "tests": deduped}


def public_names(info: dict) -> list[str]:
    vis = info.get("link_vis") or {}
    return [name for name in info["links"] if vis.get(name, "PUBLIC") in {"PUBLIC", "INTERFACE"}]


def closure(start: set[str], edges: dict[str, list[str]]) -> set[str]:
    seen = set(start)
    stack = list(start)
    while stack:
        cur = stack.pop()
        for nxt in edges.get(cur, []):
            if nxt not in seen:
                seen.add(nxt)
                stack.append(nxt)
    return seen


def object_parents(model: dict) -> dict:
    """OBJECT library -> targets that compose its objects.

    An OBJECT library's objects go into the target that links it (at any
    visibility) or names it in $<TARGET_OBJECTS:...>; only OBJECT-kind
    dependencies compose objects this way. Executables appear as
    "exe:<name>". A parent that is itself an OBJECT library composes the
    objects onward to its own parents, so the walk is transitive.
    """
    obj_kind = {n for n, info in model["libraries"].items()
                if info["kind"] == "OBJECT"}
    parents = defaultdict(set)
    for tname, info in list(model["libraries"].items()) + \
            [("exe:" + n, i) for n, i in model["executables"].items()]:
        for dep in set(info.get("links", [])) | set(info.get("objects", [])):
            if dep in obj_kind:
                parents[dep].add(tname)
    expanded = {}
    for obj in obj_kind:
        seen = set()
        stack = list(parents.get(obj, ()))
        while stack:
            parent = stack.pop()
            if parent in seen:
                continue
            seen.add(parent)
            if parent in obj_kind:
                stack.extend(parents.get(parent, ()))
        expanded[obj] = seen
    return expanded


def build_index(model: dict) -> dict:
    lib_edges = {n: info["links"] for n, info in model["libraries"].items()}
    public_edges = {n: public_names(info) for n, info in model["libraries"].items()}
    exe_edges = {}
    for name, info in model["executables"].items():
        exe_edges[name] = info["links"]
    source_to_lib = defaultdict(list)
    owner_notes = {}
    for lib, info in model["libraries"].items():
        for src in info["sources"]:
            source_to_lib[os.path.normpath(src)].append(lib)
    # An OBJECT library compiles its sources into every target that
    # composes it, so those sources are owned by the composing targets
    # too. This does not loosen the private-link rule: only OBJECT-kind
    # dependencies are composed; a private SHARED or STATIC dependency
    # still keeps its sources inside the library that links it.
    for obj, owners in object_parents(model).items():
        if not owners:
            continue
        for src in model["libraries"][obj]["sources"]:
            key = os.path.normpath(src)
            for owner in sorted(owners):
                source_to_lib[key].append(owner)
                owner_notes[(key, owner)] = obj

    exe_closure = {}
    for exe, info in model["executables"].items():
        reached = closure(set(info["links"]), {**lib_edges, **exe_edges})
        exe_closure[exe] = sorted(reached)

    tests_by_exe = defaultdict(list)
    tests_by_script = defaultdict(list)
    for test in model["tests"]:
        if test["executable"]:
            tests_by_exe[test["executable"]].append(test["name"])
        if test.get("script"):
            tests_by_script[test["script"]].append(test["name"])

    return {
        "source_to_lib": source_to_lib,
        "owner_notes": owner_notes,
        "exe_closure": exe_closure,
        "tests_by_exe": tests_by_exe,
        "tests_by_script": tests_by_script,
        "script_contributors": script_test_contributors(model["tests"]),
        "configure_modules": configure_modules(),
        "lib_edges": lib_edges,
        "public_edges": public_edges,
    }


def usd_free_exes(model: dict, index: dict) -> list[str]:
    free = []
    for exe, reached in index["exe_closure"].items():
        pxr = [lib for lib in reached if lib in PXR_LIBS or lib.startswith("usd")]
        project = [lib for lib in reached if lib in model["libraries"]]
        if pxr:
            continue
        if any(lib not in USD_FREE_SEEDS and lib in model["libraries"] for lib in project):
            # A project lib outside the USD-free seeds. Still free if THAT
            # lib's own closure has no pxr. closure() already walked links,
            # so absence of pxr above is the real test.
            pass
        if not pxr:
            free.append(exe)
    return sorted(free)


def includes_header(path: str, header_rel: str) -> bool:
    """True when a C++ file includes header_rel or its basename."""
    base = os.path.basename(header_rel)
    stem_pat = re.compile(
        r'#\s*include\s*[<"]([^>"]*%s)[>"]' % re.escape(base)
    )
    try:
        with open(path, "r", errors="replace") as fh:
            text = fh.read()
    except OSError:
        return False
    for m in stem_pat.finditer(text):
        inc = m.group(1).replace("\\", "/")
        if inc.endswith(header_rel) or inc.endswith(base):
            # Basename collisions exist (opGraph.h). Prefer a path suffix.
            if header_rel.endswith(inc) or inc.endswith("/" + base) or inc == base:
                if "/" in header_rel and "/" not in inc and base in {
                    "opGraph.h", "runtime.h", "format.h", "values.h"
                }:
                    # Ambiguous short include: accept only an exact basename
                    # match when the including file lives next to it.
                    inc_dir = os.path.dirname(path)
                    if os.path.exists(os.path.join(inc_dir, base)):
                        return os.path.normpath(os.path.join(inc_dir, base)).endswith(
                            header_rel
                        ) or header_rel.endswith(base)
                return True
    return False


def files_including(header_rel: str) -> list[str]:
    hits = []
    for dirpath, dirnames, filenames in os.walk(ROOT):
        dirnames[:] = [
            d
            for d in dirnames
            if d not in {".git", "build", "thirdparty", "plugin"}
        ]
        for fn in filenames:
            if not fn.endswith((".h", ".cpp", ".c")):
                continue
            full = os.path.join(dirpath, fn)
            rel = os.path.normpath(os.path.relpath(full, ROOT))
            if rel == os.path.normpath(header_rel):
                continue
            if includes_header(full, os.path.normpath(header_rel)):
                hits.append(rel)
    return hits


def select(paths: list[str], model: dict, index: dict, follow_headers: bool) -> dict:
    libs = set()
    reasons = defaultdict(list)
    header_fans = {}
    script_tests = set()
    for raw in paths:
        rel = os.path.normpath(raw)
        script_hit = False
        for name in index["tests_by_script"].get(rel, []):
            script_tests.add(name)
            reasons["script"].append(rel + " (-P script of " + name + ")")
            script_hit = True
        for name in index["script_contributors"].get(rel, []):
            script_tests.add(name)
            reasons["script"].append(rel + " (consumed by " + name + ")")
            script_hit = rel not in index["configure_modules"]
        if script_hit:
            continue
        if rel.startswith("libs" + os.sep) or rel.startswith("tests" + os.sep):
            owners = index["source_to_lib"].get(rel, [])
            if owners:
                for lib in owners:
                    libs.add(lib)
                    via = index.get("owner_notes", {}).get((rel, lib))
                    if via:
                        reasons[lib].append(
                            rel + " (compiled into " + via
                            + ", composed into this target)"
                        )
                    else:
                        reasons[lib].append(rel + " (compiled into this target)")
            elif follow_headers and rel.endswith((".h", ".hpp")):
                includers = files_including(rel)
                header_fans[rel] = includers
                for inc in includers:
                    for lib in index["source_to_lib"].get(inc, []):
                        libs.add(lib)
                        reasons[lib].append(inc + " includes " + rel)
                    # Test translation units are not libraries.
                    for exe, info in model["executables"].items():
                        if inc in info["sources"] or any(
                            inc.endswith(s) for s in info["sources"]
                        ):
                            libs.add("exe:" + exe)
                            reasons["exe:" + exe].append(inc + " includes " + rel)
            elif rel.endswith(".cpp"):
                reasons["unmapped"].append(rel)
        elif rel.endswith("CMakeLists.txt") or rel.startswith("cmake" + os.sep):
            libs.add("*")
            reasons["*"].append(rel)
        elif "schema.usda" in rel or rel.endswith("generatedOps.usda"):
            libs.add("rigExec")
            reasons["rigExec"].append(rel + " (schema; consumers are the USD evaluator)")

    pathset = {os.path.normpath(p) for p in paths}
    exes = []
    direct_exes = []
    if "*" in libs:
        exes = sorted(model["executables"])
        direct_exes = exes
    else:
        wanted = set()
        direct = set()
        # PRIVATE dependencies stay inside the library that links them.
        # A consumer is selected when it names the library, or when a
        # library it names publishes that dependency on its PUBLIC
        # interface. There is no hop through a private parent.
        public_edges = index["public_edges"]

        def published(start: set[str]) -> set[str]:
            return closure(start, public_edges)

        for exe, info in model["executables"].items():
            named = set(info["links"])
            reached = published(named)
            if named & libs or reached & libs or ("exe:" + exe) in libs:
                direct.add(exe)
                wanted.add(exe)
            for src in info["sources"]:
                if os.path.normpath(src) in pathset:
                    wanted.add(exe)
                    direct.add(exe)
        exes = sorted(wanted)
        direct_exes = sorted(direct)

    def names_for(exe_list: list[str]) -> list[str]:
        seen = set()
        ordered = []
        for exe in exe_list:
            for name in index["tests_by_exe"].get(exe, []):
                if name not in seen and "${" not in name:
                    seen.add(name)
                    ordered.append(name)
        return ordered

    ordered = names_for(exes)
    for name in sorted(script_tests):
        if name not in ordered:
            ordered.append(name)
    direct_tests = names_for(direct_exes)
    for name in sorted(script_tests):
        if name not in direct_tests:
            direct_tests.append(name)
    build_targets = sorted({
        target
        for name in script_tests
        for target in SCRIPT_TEST_BUILD_TARGETS.get(name, [])
    })
    return {
        "libraries": sorted(l for l in libs if not l.startswith("exe:")),
        "executables": exes,
        "direct_executables": direct_exes,
        "tests": ordered,
        "direct_tests": direct_tests,
        "build_targets": build_targets,
        "reasons": {k: v for k, v in reasons.items()},
        "header_includers": header_fans,
    }


def ctest_regex(names: list[str]) -> str:
    if not names:
        return ""
    return "^(" + "|".join(re.escape(n) for n in names) + ")$"


# Labels cmake/TestLabels.cmake writes from an executable's own link line.
PROJECT_LIBS = {
    "rigExec", "rigExecOpCore", "rigExecCompile", "rigExecEval",
    "rigExecSchedule", "rigExecVerify",
    "rigExecScene", "rigExecOracle", "rigExecRuntime", "rigExecMath",
    "rigExecMathKernels",
    "rigExecGraph", "rigExecBinary", "rigExecBake", "rigExecImaging",
    "rigExecAuthoring", "rigExecSampler", "rigExecLzma",
    "rigExecPlayback",
}


def ctest_label(model: dict, index: dict, result: dict) -> str:
    """Label regex that matches every selected executable, and no broader run.

    -L and -R are AND-ed. The regex is the union of project libraries on
    the selected executables' own link lines, so a test labeled
    rigExecImaging still matches when the edit is in a library imaging
    publishes. An executable with no project-library label cannot be
    matched that way; callers then use -R alone. A selection containing a
    script test (no executable, so no label) also falls back to -R: a
    label tier would AND the script test out of the run.
    """
    exe_tests = set()
    for exe in result["direct_executables"]:
        exe_tests.update(index["tests_by_exe"].get(exe, []))
    if any(name not in exe_tests for name in result["direct_tests"]):
        return ""
    free = set(usd_free_exes(model, index))
    direct = result["direct_executables"]
    if direct and all(exe in free for exe in direct):
        return "^usd-free$"
    labels = []
    for exe in direct:
        info = model["executables"].get(exe)
        if not info:
            return ""
        found = False
        for lib in info["links"]:
            if lib in PROJECT_LIBS and lib not in labels:
                labels.append(lib)
                found = True
            elif lib in PROJECT_LIBS:
                found = True
        if not found:
            return ""
    if not labels:
        return ""
    return "^(" + "|".join(re.escape(lib) for lib in labels) + ")$"


# Synthetic CMake text for --self-test: an OBJECT library linked (at any
# visibility) into a SHARED parent, a genex-composed OBJECT library, and
# a private SHARED dependency that must stay invisible to consumers.
SELF_TEST_CMAKE = """\
add_library(selObjImpl OBJECT
    libs/sel/obj_alpha.cpp
    libs/sel/obj_beta.cpp)
add_library(selParent SHARED
    libs/sel/parent.cpp)
target_link_libraries(selParent PRIVATE selObjImpl)
add_executable(testSelParent tests/testSelParent.cpp)
target_link_libraries(testSelParent PRIVATE selParent)
add_test(NAME testSelParent COMMAND testSelParent)

add_library(selGenObj OBJECT
    libs/sel/obj_genex.cpp)
add_library(selGenParent SHARED
    libs/sel/genparent.cpp
    $<TARGET_OBJECTS:selGenObj>)
add_executable(testSelGenex tests/testSelGenex.cpp)
target_link_libraries(testSelGenex PRIVATE selGenParent)
add_test(NAME testSelGenex COMMAND testSelGenex)

add_library(selPrivDep SHARED libs/sel/privdep.cpp)
add_library(selPrivParent SHARED libs/sel/privparent.cpp)
target_link_libraries(selPrivParent PRIVATE selPrivDep)
add_executable(testSelPriv tests/testSelPriv.cpp)
target_link_libraries(testSelPriv PRIVATE selPrivParent)
add_test(NAME testSelPriv COMMAND testSelPriv)
rigexec_add_op_library(selOps SOURCES libs/sel/op_alpha.cpp
    USES_TYPE_LIBRARIES selTypes)
get_target_property(_sel_ops selOps SOURCES)
add_library(selBuiltins SHARED libs/sel/builtins.cpp ${_sel_ops})
add_executable(testSelOps tests/testSelOps.cpp)
target_link_libraries(testSelOps PRIVATE selBuiltins)
add_test(NAME testSelOps COMMAND testSelOps)
add_test(NAME testSelScript COMMAND ${CMAKE_COMMAND} -DSCRATCH_DIR=x
    -P "${CMAKE_CURRENT_SOURCE_DIR}/tests/checkSelScript.cmake")
"""

# The imaging inventory at the base of the registry split: every
# libs/rigExecImaging/registry*.cpp and the guide bounds/extent sources
# select these 16 executables and 19 tests, before and after the domain
# sources moved into private OBJECT libraries.
IMAGING_SOURCES = [
    "libs/rigExecImaging/registryCache.cpp",
    "libs/rigExecImaging/registryCapi.cpp",
    "libs/rigExecImaging/registryDiagnostics.cpp",
    "libs/rigExecImaging/registryDirectory.cpp",
    "libs/rigExecImaging/registryFrameDemand.cpp",
    "libs/rigExecImaging/registryInvalidation.cpp",
    "libs/rigExecImaging/registryLifecycle.cpp",
    "libs/rigExecImaging/registryPreview.cpp",
    "libs/rigExecImaging/registryPublication.cpp",
    "libs/rigExecImaging/registryUpstream.cpp",
    "libs/rigExecImaging/registryWarming.cpp",
    "libs/rigExecImaging/registryWarmWork.cpp",
    "libs/rigExecImaging/guideBounds.cpp",
    "libs/rigExecImaging/guideExtent.cpp",
]
IMAGING_EXECUTABLES = [
    "benchCommitLag",
    "benchPlayback",
    "probeImagingPipeline",
    "testRigExecDrivenSwitch",
    "testRigExecFrameDemand",
    "testRigExecOnionSkin",
    "testRigExecImaging",
    "testRigExecImagingFrameCache",
    "testRigExecImagingMultiStage",
    "testRigExecImagingPlayback",
    "testRigExecImagingRender",
    "testRigExecLiveDebug",
    "testRigExecNoAuthoring",
    "testRigExecProfilerApi",
    "testRigExecStepMaps",
    "testRigExecTouchPose",
    "testRigExecUpstreamInputs",
    "testRigExecWeightOverlay",
]
IMAGING_TESTS = [
    "testRigExecDrivenSwitch",
    "testRigExecFrameDemand",
    "testRigExecOnionSkin",
    "testRigExecImaging",
    "testRigExecImagingFineClusters",
    "testRigExecImagingFineClustersReference",
    "testRigExecImagingFrameCache",
    "testRigExecImagingMultiStage",
    "testRigExecImagingPlayback",
    "testRigExecImagingRender",
    "testRigExecLiveDebug_parallel",
    "testRigExecLiveDebug_serial",
    "testRigExecNoAuthoring",
    "testRigExecProfilerApi",
    "testRigExecStepMaps",
    "testRigExecStepMapsChannels",
    "testRigExecStepMapsChannels_parallel",
    "testRigExecStepMapsChannels_serial",
    "testRigExecTouchPose",
    "testRigExecUpstreamInputs",
    "testRigExecUpstreamInputsCones_grain0_parallel",
    "testRigExecUpstreamInputsCones_grain0_serial",
    "testRigExecUpstreamInputsCones_parallel",
    "testRigExecUpstreamInputsCones_serial",
    "testRigExecUpstreamInputsGraph_serial",
    "testRigExecWeightOverlay",
]


def self_test() -> int:
    """Run parse()/select() against synthetic CMake text and the real tree."""
    failures = []

    def check(label: str, got: list, want: list) -> None:
        if sorted(got) == sorted(want):
            print(f"  ok   {label}")
        else:
            failures.append(label)
            print(f"  FAIL {label}")
            print(f"       got  {sorted(got)}")
            print(f"       want {sorted(want)}")

    model = parse(SELF_TEST_CMAKE)
    index = build_index(model)

    # (a) A source compiled into an OBJECT library selects the tests of
    # the target that composes the library, at any link visibility.
    res = select(["libs/sel/obj_alpha.cpp"], model, index, False)
    check("object source selects the parent's executables",
          res["direct_executables"], ["testSelParent"])
    check("object source selects the parent's tests",
          res["direct_tests"], ["testSelParent"])

    # (b) $<TARGET_OBJECTS:...> composition selects the same way.
    res = select(["libs/sel/obj_genex.cpp"], model, index, False)
    check("genex-composed object source selects the parent's executables",
          res["direct_executables"], ["testSelGenex"])
    check("genex-composed object source selects the parent's tests",
          res["direct_tests"], ["testSelGenex"])

    # (c) A private SHARED dependency still selects no consumer.
    res = select(["libs/sel/privdep.cpp"], model, index, False)
    check("private SHARED dependency selects no executable",
          res["direct_executables"], [])
    check("private SHARED dependency selects no test",
          res["direct_tests"], [])

    # (c2) An op library's source selects the tests of the module that
    # compiles its SOURCES, read through get_target_property.
    res = select(["libs/sel/op_alpha.cpp"], model, index, False)
    check("op library source selects the composing module's tests",
          res["direct_tests"], ["testSelOps"])

    # (d) The real repository: every moved imaging domain source still
    # resolves to the pre-split 15-executable / 18-test inventory.
    real_model = parse_cmake_files()
    real_index = build_index(real_model)
    res = select(["libs/rigExecOps/deform/matrixDeformOp.cpp"], real_model,
                 real_index, False)
    parity = ["testRigExecBakedOpParity", "testRigExecBakedOpParityScalar"]
    check("a built-in op source selects the baked-vs-op probes",
          [t for t in parity if t in res["direct_tests"]], parity)
    for src in IMAGING_SOURCES:
        res = select([src], real_model, real_index, False)
        check(f"{src} selects the imaging executables",
              res["direct_executables"], IMAGING_EXECUTABLES)
        check(f"{src} selects the imaging tests",
              res["direct_tests"], IMAGING_TESTS)
    res = select(list(IMAGING_SOURCES), real_model, real_index, False)
    check("the imaging sources together select the imaging executables",
          res["direct_executables"], IMAGING_EXECUTABLES)
    check("the imaging sources together select the imaging tests",
          res["direct_tests"], IMAGING_TESTS)

    res = select(["tests/checkSelScript.cmake"], model, index, False)
    check("a -P script selects its script test",
          res["direct_tests"], ["testSelScript"])
    res = select(["cmake/exportManifests.cmake"], real_model, real_index, False)
    check("exportManifests.cmake selects the manifest script tests",
          res["direct_tests"],
          ["testRigExecExactFpFragment", "testRigExecInstallStaging",
           "testRigExecSdkInstallSpaces"])
    check("exportManifests.cmake names the manifest producer target",
          res["build_targets"], ["rigexecSdkManifests"])
    res = select(["tests/checkInstallStaging.cmake"], real_model, real_index, False)
    check("checkInstallStaging.cmake selects its script test",
          res["direct_tests"], ["testRigExecInstallStaging"])
    res = select(["tests/checkExactFpFragment.cmake"], real_model, real_index, False)
    check("checkExactFpFragment.cmake selects its script test",
          res["direct_tests"], ["testRigExecExactFpFragment"])
    res = select(["tests/installStaging/CMakeLists.txt"], real_model, real_index, False)
    check("the staging fixture list selects its test, not every test",
          res["direct_tests"], ["testRigExecInstallStaging"])
    res = select(["cmake/installManifests.cmake"], real_model, real_index, False)
    check("installManifests.cmake selects the staging test",
          [t for t in res["direct_tests"] if t == "testRigExecInstallStaging"],
          ["testRigExecInstallStaging"])
    check("installManifests.cmake, a configure module, selects every executable",
          res["direct_executables"], sorted(real_model["executables"]))
    res = select(["cmake/verifyManifests.cmake"], real_model, real_index, False)
    check("verifyManifests.cmake selects the install tests",
          res["direct_tests"],
          ["testRigExecInstallStaging", "testRigExecSdkInstallSpaces"])
    res = select(["cmake/manifestRelocate.cmake"], real_model, real_index, False)
    check("manifestRelocate.cmake selects the manifest script tests",
          res["direct_tests"],
          ["testRigExecExactFpFragment", "testRigExecInstallStaging",
           "testRigExecSdkInstallSpaces"])

    # (f) A selection mixing an executable test with script tests must
    # not emit a label tier: -L AND -R would exclude both script tests.
    res = select(["cmake/exportManifests.cmake",
                  "tests/testRigExecCompiledProgram.cpp"],
                 real_model, real_index, False)
    check("the mixed pair selects the program and manifest tests",
          res["direct_tests"],
          ["testRigExecCompiledProgram", "testRigExecExactFpFragment",
           "testRigExecInstallStaging", "testRigExecSdkInstallSpaces"])
    mixed_label = ctest_label(real_model, real_index, res)
    if mixed_label:
        failures.append("mixed script selection emits no label tier")
        print(f"  FAIL mixed script selection emits no label tier (got {mixed_label!r})")
    else:
        print("  ok   mixed script selection emits no label tier")
    # An executable-only selection still emits its label tier.
    res_exe_only = select(["tests/testRigExecCompiledProgram.cpp"],
                          real_model, real_index, False)
    if not ctest_label(real_model, real_index, res_exe_only):
        failures.append("executable-only selection keeps its label tier")
        print("  FAIL executable-only selection keeps its label tier")
    else:
        print("  ok   executable-only selection keeps its label tier")

    contributors = real_index["script_contributors"]
    check("contributor keys match the lookup normalization",
          sorted(contributors), sorted(os.path.normpath(k) for k in contributors))
    check("exporter selects the manifest tests (native separators)",
          contributors.get(os.path.join("cmake", "exportManifests.cmake"), []),
          ["testRigExecInstallStaging", "testRigExecExactFpFragment",
           "testRigExecSdkInstallSpaces"])
    check("fixture selects only the staging test (native separators)",
          contributors.get(
              os.path.join("tests", "installStaging", "CMakeLists.txt"), []),
          ["testRigExecInstallStaging"])
    for name in ("testRigExecInstallStaging", "testRigExecExactFpFragment"):
        check(f"{name} names the manifest producer target",
              SCRIPT_TEST_BUILD_TARGETS.get(name, []),
              ["rigexecSdkManifests"])

    if failures:
        print(f"self-test FAILED: {len(failures)} check(s)")
        for label in failures:
            print(f"  {label}")
        return 1
    print("self-test ok")
    return 0


def snapshot(model: dict, index: dict) -> dict:
    by_lib = defaultdict(list)
    for exe, reached in index["exe_closure"].items():
        for lib in reached:
            if lib in model["libraries"]:
                by_lib[lib].append(exe)
    tests_for_lib = {}
    for lib, exes in by_lib.items():
        names = []
        for exe in sorted(set(exes)):
            names.extend(index["tests_by_exe"].get(exe, []))
        tests_for_lib[lib] = sorted({n for n in names if "${" not in n})
    free = usd_free_exes(model, index)
    return {
        "libraries": {
            name: {
                "kind": info["kind"],
                "sources": info["sources"],
                "links": info["links"],
            }
            for name, info in sorted(model["libraries"].items())
        },
        "executables": {
            name: {"sources": info["sources"], "links": info["links"],
                   "closure": index["exe_closure"][name]}
            for name, info in sorted(model["executables"].items())
        },
        "tests": model["tests"],
        "tests_for_library": tests_for_lib,
        "usd_free_executables": free,
        "notes": [
            "Transitive selection follows PUBLIC and INTERFACE links. PRIVATE links do not pull consumers.",
            "rigexec_add_graph_test cone and graph variants are synthesized.",
            "Example-fixture loops (IN LISTS) are not expanded.",
            "A change inside libs/rigExec selects every test that links the rigExec shared library or a library that PUBLIC-links it.",
            "rigExecScene and rigExecOracle are selected from the executables and PUBLIC parents that name them.",
        ],
    }


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", nargs="*", help="repo-relative paths (as from git diff --name-only)")
    parser.add_argument("--json", help="write the full source-to-test snapshot")
    parser.add_argument("--diff", metavar="REV", help="select paths from git diff REV")
    parser.add_argument("--no-headers", action="store_true",
                        help="do not scan includers of changed headers")
    parser.add_argument("--explain", action="store_true")
    parser.add_argument("--self-test", action="store_true",
                        help="check the OBJECT-source rule and exit")
    args = parser.parse_args(argv)

    self_test_status = 0
    if args.self_test:
        self_test_status = self_test()
        if not args.paths and not args.json and not args.diff:
            return self_test_status

    model = parse_cmake_files()
    index = build_index(model)

    if args.json:
        payload = snapshot(model, index)
        os.makedirs(os.path.dirname(os.path.abspath(args.json)), exist_ok=True)
        with open(args.json, "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2)
            fh.write("\n")
        print(f"wrote {args.json} ({len(model['tests'])} tests, {len(model['executables'])} executables)")

    paths = list(args.paths)
    if args.diff:
        import subprocess
        out = subprocess.check_output(
            ["git", "diff", "--name-only", args.diff], cwd=ROOT, text=True
        )
        paths.extend(line.strip() for line in out.splitlines() if line.strip())

    if not paths and not args.json and not args.self_test:
        parser.error("pass paths, --diff REV, or --json FILE")

    if paths:
        result = select(paths, model, index, follow_headers=not args.no_headers)
        print("paths:")
        for p in paths:
            print(f"  {p}")
        print("libraries:")
        for lib in result["libraries"] or ["(none)"]:
            print(f"  {lib}")
        print(
            f"direct executables ({len(result['direct_executables'])}) "
            "(name the library, or link one that publishes it):"
        )
        for exe in result["direct_executables"]:
            print(f"  {exe}")
        print(
            f"direct tests ({len(result['direct_tests'])}):"
        )
        for name in result["direct_tests"]:
            print(f"  {name}")
        print(
            f"transitive executables ({len(result['executables'])}) "
            "(public link closure):"
        )
        for exe in result["executables"]:
            print(f"  {exe}")
        print(f"transitive tests ({len(result['tests'])}):")
        for name in result["tests"]:
            print(f"  {name}")
        regex = ctest_regex(result["direct_tests"])
        label = ctest_label(model, index, result)
        if regex and label:
            print("ctest (direct):")
            print(
                f"  ctest --test-dir build -L '{label}' -R '{regex}' "
                "--output-on-failure"
            )
        elif regex:
            print("ctest (direct):")
            print(f"  ctest --test-dir build -R '{regex}' --output-on-failure")
        if result["direct_executables"] or result["build_targets"]:
            print("build (direct):")
            print(
                "  cmake --build build --target "
                + " ".join(result["direct_executables"] + result["build_targets"])
            )
        if args.explain:
            print("why:")
            for key, lines in result["reasons"].items():
                for line in lines:
                    print(f"  {key}: {line}")
            if result["header_includers"]:
                print("header includers:")
                for header, incs in result["header_includers"].items():
                    print(f"  {header}: {len(incs)} files")
        print(
            "note: the direct set is the inner loop. bin/test_changed.sh "
            "--run builds those targets and runs the ctest line. The "
            "transitive set is what to run before pushing. Private dependencies "
            "do not select the dependents of the library that links them."
        )
    return self_test_status


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
