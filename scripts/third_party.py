"""Writes THIRD_PARTY_NOTICES.md with the licence files of every Rust library built into the viewer
and the trainer for this computer's platform appended.

    python scripts/third_party.py <output file>
"""
import json
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANIFESTS = [ROOT / "Cargo.toml", ROOT / "crates" / "n2v_train" / "Cargo.toml"]
NAMES = re.compile(r"^(licen[cs]e|copying|notice|unlicense)", re.I)


def host():
    out = subprocess.run(["rustc", "-vV"], capture_output=True, text=True, check=True).stdout
    return re.search(r"^host: (\S+)", out, re.M).group(1)


def packages(manifest, triple):
    meta = json.loads(subprocess.run(
        ["cargo", "metadata", "--format-version", "1", "--locked", "--filter-platform", triple,
         "--manifest-path", str(manifest)], capture_output=True, text=True, check=True).stdout)
    pkgs = {p["id"]: p for p in meta["packages"]}
    nodes = {n["id"]: n for n in meta["resolve"]["nodes"]}
    members = set(meta["workspace_members"])
    seen, todo = set(), list(members)
    while todo:
        i = todo.pop()
        if i in seen:
            continue
        seen.add(i)
        for d in nodes[i]["deps"]:
            if any(k["kind"] is None for k in d["dep_kinds"]):
                todo.append(d["pkg"])
    return [pkgs[i] for i in seen - members]


def main():
    out = Path(sys.argv[1])
    triple = host()
    found = {}
    for m in MANIFESTS:
        for p in packages(m, triple):
            found[(p["name"], p["version"])] = p
    texts, none = {}, []
    for key in sorted(found):
        p = found[key]
        folder = Path(p["manifest_path"]).parent
        files = sorted(f for f in folder.iterdir() if f.is_file() and NAMES.match(f.name))
        if p.get("license_file"):
            f = folder / p["license_file"]
            if f.is_file() and f not in files:
                files.append(f)
        if not files:
            none.append(f"{key[0]} {key[1]} ({p.get('license') or 'no licence given'})")
        for f in files:
            t = f.read_text(encoding="utf-8", errors="replace").replace("\r\n", "\n").strip()
            texts.setdefault(t, []).append(f"{key[0]} {key[1]}")

    s = (ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8").rstrip() + "\n"
    s += f"\n## Rust libraries ({triple})\n"
    for t, users in sorted(texts.items(), key=lambda x: x[1][0]):
        s += f"\n### {', '.join(users)}\n\n```\n{t}\n```\n"
    if none:
        s += "\n### No licence file in the package\n\n" + "".join(f"- {n}\n" for n in none)
    out.write_text(s, encoding="utf-8", newline="\n")
    print(f"{out}: {len(found)} libraries, {len(texts)} licence texts")


main()
