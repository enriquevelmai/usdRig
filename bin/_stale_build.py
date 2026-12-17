"""One line on stderr when a source is newer than the built libraries.

The launchers' --no-build runs this in place of the build: it reads
modification times only and never fails.

Usage: python bin/_stale_build.py <checkout> <build dir>
"""

import os
import sys

_SCRIPTS = ("CMakeLists.txt", ".cmake")
_SOURCES = (".cpp", ".h", ".hpp", ".glsl", ".usda", ".fbs")
_LIBRARIES = (".dll", ".so", ".dylib", ".pyd")
# usdNoodles is built into extensions of its own, in a folder of their own.
_NOODLES = os.path.join("plugin", "usdNoodles", "native")
_NOODLES_LIBRARIES = os.path.join("python", "UsdNoodles", "native")
# What CMake writes each time it configures, for Ninja, Make and Visual
# Studio: an edited build script need not relink any library.
_CONFIGURED = ("build.ninja", "cmake.check_cache", "generate.stamp")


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
    """The newest source that is newer than the libraries built from it, or
    build script newer than the last configure, else None; "" when there is
    no built library to compare with."""
    if not os.path.isdir(build):
        return ""
    built, _ = _newest(_files(build, _LIBRARIES, False))
    if not built:
        return ""
    extensions = os.path.join(build, _NOODLES_LIBRARIES)
    noodles_built, _ = _newest(_files(extensions, _LIBRARIES, False))
    noodles = os.path.join(checkout, _NOODLES) + os.sep
    configured = built
    for folder in (build, os.path.join(build, "CMakeFiles")):
        configured = max(configured, _newest(_files(folder, _CONFIGURED, False))[0])
    scripts = list(_files(checkout, _SCRIPTS, False))
    own, rest = [], []
    for folder in ("libs", "plugin", "cmake"):
        found = _files(os.path.join(checkout, folder), _SCRIPTS + _SOURCES, True)
        for entry in found:
            if entry.name.endswith(_SCRIPTS):
                scripts.append(entry)
            else:
                (own if entry.path.startswith(noodles) else rest).append(entry)
    stale = []
    for group, library in (
        (rest, built),
        (own, noodles_built or built),
        (scripts, configured),
    ):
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
