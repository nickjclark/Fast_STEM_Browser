"""Write crates/engine/src/spectrum/edges.rs from exspy's table of EELS edge onsets.

    python make_eels_edges.py <eels_binding_energies.json from the exspy package> <edges.rs to write>

The JSON file is data only: it is read, never run. exspy is GPL-3.0-or-later.
"""
import json
import sys

src, out = sys.argv[1], sys.argv[2]
with open(src, encoding="utf-8", newline="") as f:
    table = json.load(f)["elements"]

# Atomic number order.
ORDER = ("H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa U Np Pu Am Cm Bk Cf").split()
SHELLS = ["K", "L1", "L2", "L3", "L2,3", "M1", "M2", "M3", "M4", "M5", "M4,5", "N1", "N2", "N3", "N4", "N5", "N4,5", "N6", "N7", "N6,7", "O1", "O2", "O3", "O4", "O5", "O4,5"]

rows = []
for el in ORDER:
    if el not in table:
        continue
    for shell, d in table[el].items():
        if shell.endswith("a"):
            continue  # exspy leaves these out of its edge search
        if shell not in SHELLS:
            raise SystemExit(f"unknown shell {shell} of {el}")
        rows.append((ORDER.index(el), SHELLS.index(shell), el, shell, float(d["onset_energy (eV)"]), d["relevance"] == "Major"))
rows.sort()

lines = [
    "//! Onset energies of EELS edges, element by element: the element, the edge, its onset in eV and",
    "//! whether it is a major edge. Taken from the table of edges in exspy (GPL-3.0-or-later,",
    "//! https://github.com/hyperspy/exspy, file `eels_binding_energies.json`), written by",
    "//! `scripts/make_eels_edges.py`: do not edit by hand.",
    "",
    "/// The elements that have edges, by atomic number.",
    "pub const ELEMENTS: &[&str] = &[" + ", ".join(f'"{e}"' for e in ORDER if e in table) + "];",
    "",
    "/// The elements as a list to choose from: None, then each element.",
    "pub const ELEMENT_CHOICES: &[&str] = &[\"None\", " + ", ".join(f'"{e}"' for e in ORDER if e in table) + "];",
    "",
    "/// Every edge's name, as the table writes it.",
    "pub const EDGE_NAMES: &[&str] = &[" + ", ".join(f'"{s}"' for s in SHELLS) + "];",
    "",
    "/// An edge: element, edge name (one of `EDGE_NAMES`), onset in eV, and whether it is a major edge.",
    "pub const EDGES: &[(&str, &str, f64, bool)] = &[",
]
for _, _, el, shell, e, major in rows:
    lines.append(f'    ("{el}", "{shell}", {e!r}, {"true" if major else "false"}),')
lines.append("];")
lines.append("")
with open(out, "w", encoding="utf-8", newline="") as f:
    f.write("\n".join(lines))
print(len(rows), "edges")
