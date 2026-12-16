"""One line on stderr when a source is newer than the built libraries.

The launchers' --no-build runs this in place of the build: it reads
modification times only and never fails.

Usage: python bin/_stale_build.py <checkout> <build dir>
"""

import os
import sys

_SOURCES = (
    ".cpp",
    ".h",
    ".hpp",
    ".glsl",
    ".usda",
    ".fbs",
    ".cmake",
    "CMakeLists.txt",
)
_LIBRARIES = (".dll", ".so", ".dylib", ".pyd")
# usdNoodles is built into extensions of its own, in a folder of their own.
_NOODLES = os.path.join("plugin", "usdNoodles", "native")
_NOODLES_LIBRARIES = os.path.join("python", "UsdNoodles", "native")


def _newest(entries):
    """The latest change among \\p entries, and whose; one that is gone or
    leads nowhere has none."""
    newest, path = 0.0, None
    for entry in entries:
        try:
            changed = entry.stat().st_mtime
        except OSError:
            continue
        if changed > newest:
            newest, path = changed, entry.path
    return newest, path


def _files(root, suffixes, recurse):
    """The files under \\p root named with one of \\p suffixes."""
    folders = [root]
    while folders:
        try:
            with os.scandir(folders.pop()) as scan:
                entries = list(scan)
        except OSError:
            continue
        for entry in entries:
            if entry.is_dir(follow_symlinks=False):
                if recurse:
                    folders.append(entry.path)
            elif entry.name.endswith(suffixes):
                yield entry


def stale_source(checkout, build):
    """The newest source that is newer than the libraries built from it, else
    None; "" when there is no built library to compare with."""
    if not os.path.isdir(build):
        return ""
    built, _ = _newest(_files(build, _LIBRARIES, False))
    if not built:
        return ""
    extensions = os.path.join(build, _NOODLES_LIBRARIES)
    noodles_built, _ = _newest(_files(extensions, _LIBRARIES, False))
    noodles = os.path.join(checkout, _NOODLES) + os.sep
    sources = list(_files(checkout, ("CMakeLists.txt",), False))
    for folder in ("libs", "plugin", "cmake"):
        sources.extend(_files(os.path.join(checkout, folder), _SOURCES, True))
    own, rest = [], []
    for entry in sources:
        # An edited build script need not relink the extensions.
        mine = entry.path.startswith(noodles) and entry.name != "CMakeLists.txt"
        (own if mine else rest).append(entry)
    stale = []
    for group, library in ((rest, built), (own, noodles_built or built)):
        changed, path = _newest(group)
        if changed > library:
            stale.append((changed, path))
    return max(stale)[1] if stale else None


def main(argv):
    checkout, build = argv[1:3]
    path = stale_source(checkout, build)
    if path == "":
        print("WARNING: --no-build: no built library in %s" % build, file=sys.stderr)
    elif path:
        print(
            "WARNING: --no-build: %s is newer than the built libraries"
            % os.path.relpath(path, checkout),
            file=sys.stderr,
        )


if __name__ == "__main__":
    main(sys.argv)
