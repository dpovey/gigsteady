"""Write rust/THIRD-PARTY-LICENSES.txt: the licences of the crates compiled into gs-gyro, which the wheel ships.

Run after changing rust/gs-gyro/Cargo.lock:  python scripts/rust_licences.py
"""
import json
import subprocess
from pathlib import Path

RUST = Path(__file__).resolve().parent.parent / "rust"
OUT = RUST / "THIRD-PARTY-LICENSES.txt"
NAMES = ("LICEN", "COPYING", "NOTICE", "UNLICENSE", "COPYRIGHT")


def main():
    meta = json.loads(subprocess.run(
        ["cargo", "metadata", "--locked", "--format-version", "1", "--filter-platform", "aarch64-apple-darwin"],
        cwd=RUST / "gs-gyro", check=True, capture_output=True, text=True).stdout)
    texts = {}  # licence text -> the crates that carry it
    crates = []
    for p in sorted(meta["packages"], key=lambda p: (p["name"], p["version"])):
        if p["name"] == "gs-gyro":
            continue
        name = f"{p['name']} {p['version']}"
        crates.append(f"{name}: {p['license']}, {p['repository'] or 'https://crates.io/crates/' + p['name']}")
        files = [f for f in sorted(Path(p["manifest_path"]).parent.iterdir())
                 if f.is_file() and any(n in f.name.upper() for n in NAMES)]
        if not files:
            raise SystemExit(f"{name} has no licence file: add its text by hand")
        for f in files:
            texts.setdefault(f.read_text(errors="replace").strip(), []).append(name)
    rule = "=" * 80
    parts = ["gigsteady's gs-gyro program is compiled from these Rust crates. Their source is at the addresses below, "
             "and\ntelemetry-parser's (with gigsteady's changes) is in rust/vendor in gigsteady's repository.",
             "\n".join(crates),
             "It also contains the Rust standard library, (c) The Rust Project Contributors: MIT OR Apache-2.0,\n"
             "https://github.com/rust-lang/rust (both texts are below)"]
    parts += [f"{rule}\n{', '.join(dict.fromkeys(names))}\n{rule}\n\n{text}" for text, names in texts.items()]
    OUT.write_text("\n\n".join(parts) + "\n")
    print(f"{OUT}: {len(crates)} crates, {len(texts)} texts")


if __name__ == "__main__":
    main()
