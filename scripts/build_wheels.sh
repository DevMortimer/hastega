#!/bin/sh
# Build py3-none platform wheels that bundle the prebuilt engine (no compiler needed at install or import).
#
#   scripts/build_wheels.sh [--linux-so PATH]
#
# macOS arm64 hosts compile the dylib with clang++ and emit the macosx_11_0_arm64 wheel.
# --linux-so adds the manylinux_2_34_x86_64 wheel from a library built on glibc <= 2.34 (Ubuntu 22.04):
#   g++ -O3 -mavx2 -mfma -mbmi2 -std=c++17 -pthread -shared -fPIC -static-libstdc++ -static-libgcc -s \
#       hastega/hastega.cpp -o hastega_linux_x86_64.so
# Wheels land in dist/. The libraries are never written into the source tree.
set -eu

root=$(cd "$(dirname "$0")/.." && pwd)
linux_so=
while [ $# -gt 0 ]; do
  case $1 in
    --linux-so) linux_so=${2:?--linux-so needs a path}; shift 2 ;;
    *) echo "usage: $0 [--linux-so PATH]" >&2; exit 2 ;;
  esac
done

work=$(mktemp -d "${TMPDIR:-/tmp}/hastega-wheels.XXXXXX")
trap 'rm -rf "$work"' EXIT
mkdir -p "$root/dist"

if [ "$(uname -s)-$(uname -m)" = Darwin-arm64 ]; then
  clang++ -O3 -std=c++17 -pthread -shared -fPIC "$root/hastega/hastega.cpp" -o "$work/hastega_darwin_arm64.dylib"
  mac_lib=$work/hastega_darwin_arm64.dylib
fi
[ -n "${mac_lib:-}" ] || [ -n "$linux_so" ] || { echo "nothing to build: run on macOS arm64 or pass --linux-so" >&2; exit 1; }

python3 - "$root" "$work" "${mac_lib:-}" "$linux_so" <<'PY'
import base64, hashlib, sys, tomllib, zipfile
from pathlib import Path

root, work, mac_lib, linux_so = Path(sys.argv[1]), Path(sys.argv[2]), sys.argv[3], sys.argv[4]
project = tomllib.loads((root / "pyproject.toml").read_text())["project"]
dist_info = f"hastega-{project['version']}.dist-info"
stamp = (2026, 1, 1, 0, 0, 0)  # fixed so the same inputs give the same wheel bytes

def metadata() -> str:
    lines = [
        "Metadata-Version: 2.1", f"Name: {project['name']}", f"Version: {project['version']}",
        f"Summary: {project['description']}", f"Author: {project['authors'][0]['name']}",
        f"License: {project['license']['text']}", f"Requires-Python: {project['requires-python']}",
        "Description-Content-Type: text/plain", "Provides-Extra: test",
    ]
    lines += [f"Requires-Dist: {d}" for d in project["dependencies"]]
    lines += [f'Requires-Dist: {d}; extra == "test"' for d in project["optional-dependencies"]["test"]]
    return "\n".join(lines) + "\n\n" + (root / "README.org").read_text()

def build(tag: str, lib: Path, lib_name: str) -> Path:
    members = {f"hastega/{p.name}": p.read_bytes() for p in sorted((root / "hastega").glob("*.py"))}
    members["hastega/hastega.cpp"] = (root / "hastega" / "hastega.cpp").read_bytes()
    members[f"hastega/{lib_name}"] = lib.read_bytes()
    members[f"{dist_info}/METADATA"] = metadata().encode()
    members[f"{dist_info}/WHEEL"] = f"Wheel-Version: 1.0\nGenerator: scripts/build_wheels.sh\nRoot-Is-Purelib: false\nTag: py3-none-{tag}\n".encode()
    members[f"{dist_info}/entry_points.txt"] = b"[console_scripts]\nhastega = hastega.cli:main\n"
    members[f"{dist_info}/top_level.txt"] = b"hastega\n"
    members[f"{dist_info}/licenses/LICENSE"] = (root / "LICENSE").read_bytes()
    record = [
        f"{n},sha256={base64.urlsafe_b64encode(hashlib.sha256(d).digest()).rstrip(b'=').decode()},{len(d)}"
        for n, d in members.items()
    ]
    record.append(f"{dist_info}/RECORD,,")
    members[f"{dist_info}/RECORD"] = ("\n".join(record) + "\n").encode()
    out = root / "dist" / f"hastega-{project['version']}-py3-none-{tag}.whl"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED, compresslevel=9) as z:
        for name, data in members.items():
            info = zipfile.ZipInfo(name, stamp)
            info.external_attr = (0o755 if name.endswith((".so", ".dylib")) else 0o644) << 16
            info.compress_type = zipfile.ZIP_DEFLATED
            z.writestr(info, data)
    return out

built = []
if mac_lib:
    built.append(build("macosx_11_0_arm64", Path(mac_lib), "hastega_darwin_arm64.dylib"))
if linux_so:
    built.append(build("manylinux_2_34_x86_64", Path(linux_so), "hastega_linux_x86_64.so"))
for w in built:
    print(w, w.stat().st_size, hashlib.sha256(w.read_bytes()).hexdigest())
PY
