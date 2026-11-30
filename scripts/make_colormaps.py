"""Writes the viewer's colour map tables from the installed cmasher and matplotlib packages.

    python scripts/make_colormaps.py          write the tables
    python scripts/make_colormaps.py --check  stop with an error if the tables are out of date

Writes, in crates/colormaps:
    src/tables.bin    every map as 8-bit RGB, one after another
    src/tables.rs     each map's name, family, group and place in tables.bin
    tests/samples.txt colours read back separately, for the Rust tests

Sequential maps have 256 entries. Diverging maps have 511, so zero is exactly the middle one.
Colours are converted to 8 bits the way matplotlib does it (value * 255, rounded down), which is
also what the Python app shows.

A map's position is its saved number, so existing maps keep their place and new ones go at the end.
"""

import importlib.metadata
import importlib.util
import pathlib
import re
import sys

import matplotlib
import numpy as np
from matplotlib.colors import ListedColormap

# cmasher's table files are read directly. Importing the package also imports colorspacious,
# which it needs only for its plotting helpers and which crashes Python on some installs.
CMASHER = pathlib.Path(importlib.util.find_spec("cmasher").submodule_search_locations[0])
CMASHER_VERSION = importlib.metadata.version("cmasher")

CRATE = pathlib.Path(__file__).resolve().parent.parent / "crates" / "colormaps"
TABLES_BIN = CRATE / "src" / "tables.bin"
TABLES_RS = CRATE / "src" / "tables.rs"
SAMPLES = CRATE / "tests" / "samples.txt"

SEQUENTIAL_LEN = 256
DIVERGING_LEN = 511

# The picker's groups, in the order shown. Every CMasher sequential map must be in exactly one.
GROUPS = {
    "Standard": ["Grey", "Inferno", "Viridis", "neutral"],
    "Warm": ["amber", "apple", "ember", "fall", "flamingo", "sepia", "sunburst"],
    "Pink and purple": ["amethyst", "bubblegum", "gothic", "voltage"],
    "Blue": ["arctic", "cosmic", "freeze", "horizon", "ocean", "sapphire"],
    "Green": ["emerald", "jungle", "nuclear", "swamp", "toxic", "tree"],
    "Multicolour": ["chroma", "dusk", "eclipse", "gem", "ghostlight", "lavender", "lilac", "neon", "pepper", "rainforest", "savanna", "torch", "tropical"],
}
DIVERGING_GROUP = "Diverging"


def to_bytes(cmap, n):
    """n evenly spaced colours, as matplotlib itself gives them in 8 bits."""
    return np.asarray(cmap(np.linspace(0, 1, n), bytes=True))[:, :3].astype(np.uint8)


def display_name(name):
    return name[0].upper() + name[1:]


def cmasher_types():
    """Each CMasher map's family, from the list the package ships."""
    spec = importlib.util.spec_from_file_location("cmasher_types", CMASHER / "_known_cmap_types.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module._CMASHER_BUILTIN_MAP_TYPES


def cmasher_map(name):
    """The map as CMasher itself builds it from its file."""
    rgb = np.load(CMASHER / "colormaps" / f"cm_{name}.npy").tolist()
    return ListedColormap(rgb, name)


def wanted_maps():
    """(name, family, group, table) for every map, in no particular order."""
    files = sorted(p.stem[3:] for p in (CMASHER / "colormaps").glob("cm_*.npy"))
    family = cmasher_types()
    sequential = [n for n in files if family[n] == "sequential"]
    diverging = [n for n in files if family[n] == "diverging"]
    grouped = [n for names in GROUPS.values() for n in names if n not in ("Grey", "Inferno", "Viridis")]
    if sorted(grouped) != sequential:
        raise SystemExit(f"GROUPS doesn't match cmasher's sequential maps: {sorted(set(grouped) ^ set(sequential))}")
    group_of = {n: g for g, names in GROUPS.items() for n in names}

    grey = np.repeat(np.arange(256, dtype=np.uint8)[:, None], 3, axis=1)
    maps = [
        ("Grey", "Sequential", "Standard", grey),
        ("Inferno", "Sequential", "Standard", to_bytes(matplotlib.colormaps["inferno"], SEQUENTIAL_LEN)),
        ("Viridis", "Sequential", "Standard", to_bytes(matplotlib.colormaps["viridis"], SEQUENTIAL_LEN)),
    ]
    for n in sequential:
        maps.append((display_name(n), "Sequential", group_of[n], to_bytes(cmasher_map(n), SEQUENTIAL_LEN)))
    for n in diverging:
        maps.append((display_name(n), "Diverging", DIVERGING_GROUP, to_bytes(cmasher_map(n), DIVERGING_LEN)))
    return maps


def in_saved_order(maps):
    """Existing maps keep their positions. New ones are added at the end."""
    by_name = {m[0]: m for m in maps}
    old = re.findall(r'name: "([^"]+)"', TABLES_RS.read_text(encoding="utf-8")) if TABLES_RS.exists() else []
    gone = [n for n in old if n not in by_name]
    if gone:
        raise SystemExit(f"Maps in the tables are missing from the packages, so saved numbers would move: {gone}")
    return [by_name[n] for n in old] + [m for m in maps if m[0] not in old]


def rust_source(maps):
    lines = [
        "// Written by scripts/make_colormaps.py. Don't edit by hand.",
        f"// CMasher {CMASHER_VERSION}, matplotlib {matplotlib.__version__}. Licences: THIRD_PARTY_NOTICES.md.",
        "",
        "use crate::{Entry, Family};",
        "",
        'pub(crate) static DATA: &[u8] = include_bytes!("tables.bin");',
        "",
        f"pub(crate) static ENTRIES: [Entry; {len(maps)}] = [",
    ]
    offset = 0
    for name, family, group, table in maps:
        lines.append(f'    Entry {{ name: "{name}", family: Family::{family}, group: "{group}", offset: {offset}, len: {len(table)} }},')
        offset += len(table) * 3
    lines += ["];", ""]
    groups = list(GROUPS) + [DIVERGING_GROUP]
    lines.append(f"pub(crate) static GROUPS: [&str; {len(groups)}] = [{', '.join(chr(34) + g + chr(34) for g in groups)}];")
    lines.append("")
    names = [m[0] for m in maps]
    for const, name in [("GREY", "Grey"), ("INFERNO", "Inferno"), ("VIRIDIS", "Viridis"), ("TORCH", "Torch"), ("ICEBURN", "Iceburn"), ("WATERMELON", "Watermelon")]:
        lines.append(f"pub(crate) const {const}: u16 = {names.index(name)};")
    return "\n".join(lines) + "\n"


def samples_text(maps):
    """Colours worked out straight from each package's data, separately from the tables above."""
    lines = ["# name entry r g b"]
    for name, _family, _group, table in maps:
        n = len(table)
        for i in sorted({0, 1, n // 4, n // 2, 3 * n // 4, n - 2, n - 1}):
            if name == "Grey":
                r, g, b = i, i, i
            else:
                if name in ("Inferno", "Viridis"):
                    source = np.asarray(matplotlib.colormaps[name.lower()].colors)
                else:
                    source = np.load(CMASHER / "colormaps" / f"cm_{name.lower()}.npy")
                # A file with more entries than the table is sampled as matplotlib does.
                k = min(int(i / (n - 1) * len(source)), len(source) - 1)
                r, g, b = (source[k] * 255).astype(np.uint8)
            lines.append(f"{name} {i} {r} {g} {b}")
    return "\n".join(lines) + "\n"


def main():
    maps = in_saved_order(wanted_maps())
    binary = b"".join(m[3].tobytes() for m in maps)
    source = rust_source(maps)
    samples = samples_text(maps)
    if "--check" in sys.argv:
        same = TABLES_BIN.exists() and TABLES_BIN.read_bytes() == binary and TABLES_RS.read_text(encoding="utf-8") == source and SAMPLES.read_text(encoding="utf-8") == samples
        if not same:
            raise SystemExit("The colour map tables are out of date.")
        print(f"{len(maps)} maps, up to date")
        return
    TABLES_BIN.parent.mkdir(parents=True, exist_ok=True)
    SAMPLES.parent.mkdir(parents=True, exist_ok=True)
    TABLES_BIN.write_bytes(binary)
    TABLES_RS.write_text(source, encoding="utf-8", newline="\n")
    SAMPLES.write_text(samples, encoding="utf-8", newline="\n")
    print(f"{len(maps)} maps, {len(binary)} bytes")


if __name__ == "__main__":
    main()
