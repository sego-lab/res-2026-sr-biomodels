"""Download Dataset7.xlsx of the clot-model publication and write one CSV per worksheet.

    python hypotheses/clot/scripts/fetch_data.py                 # download, verify, convert
    python hypotheses/clot/scripts/fetch_data.py --from-file X   # convert a local copy after verifying it

Source: the repository accompanying Ghetmiri DE, Venturi AJ, Cohen MJ, Menezes AA 2024, "Quick
model-based viscoelastic clot strength predictions from blood protein concentrations for
cybermedical coagulation control", Nat Commun 15:314, doi:10.1038/s41467-023-44231-w (PMID
38182562), at the pinned commit below (the repository head, 2023-09-30). The workbook is accepted
only if its sha256 equals SHA256.

Writes hypotheses/clot/data/source/: Dataset7.xlsx (unmodified), CATData.csv, TEGData.csv,
Fits.csv, Factor.csv and MANIFEST.json. Each CSV holds the worksheet grid cell by cell: numbers
as stored in the workbook XML, shared strings resolved, empty cells empty; no header is promoted
and no value is converted. Standard library only.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT / "hypotheses" / "clot" / "data" / "source"

REPO = "SYBORGS-Lab/Viscoelastic-Clot-Model"
COMMIT = "ae94fddcc718e7e3e67a0148eefe66df09ddfe29"
FILE = "Dataset7.xlsx"
URL = f"https://raw.githubusercontent.com/{REPO}/{COMMIT}/{FILE}"
SHA256 = "4dbf82bfc2480876c33f9af09c20d8c326b21b82167179b24581c32ac97a442f"
SHEETS = ("CATData", "TEGData", "Fits", "Factor")

NS = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
      "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships",
      "pr": "http://schemas.openxmlformats.org/package/2006/relationships"}


def sha256(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def download(url: str) -> bytes:
    """GET url with curl when it is installed (urllib returned truncated bodies on the machine that
    built this directory), otherwise with urllib."""
    if shutil.which("curl"):
        return subprocess.run(["curl", "-sSfL", url], check=True, capture_output=True).stdout
    with urllib.request.urlopen(url, timeout=60) as r:
        return r.read()


def column_index(ref: str) -> int:
    """0-based column of a cell reference such as 'K12'."""
    n = 0
    for ch in re.match(r"[A-Z]+", ref).group(0):
        n = n * 26 + ord(ch) - 64
    return n - 1


def read_sheets(xlsx: bytes) -> dict[str, list[list[str]]]:
    """Every worksheet as a rectangular grid of cell strings."""
    z = zipfile.ZipFile(io.BytesIO(xlsx))
    wb = ET.fromstring(z.read("xl/workbook.xml"))
    rels = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
    target = {r.get("Id"): r.get("Target") for r in rels.findall("pr:Relationship", NS)}
    shared = []
    if "xl/sharedStrings.xml" in z.namelist():
        for si in ET.fromstring(z.read("xl/sharedStrings.xml")).findall("m:si", NS):
            shared.append("".join(t.text or "" for t in si.iter(f"{{{NS['m']}}}t")))
    out = {}
    for sh in wb.find("m:sheets", NS):
        path = "xl/" + target[sh.get(f"{{{NS['r']}}}id")].removeprefix("/xl/").removeprefix("xl/")
        cells = {}
        for row in ET.fromstring(z.read(path)).find("m:sheetData", NS).findall("m:row", NS):
            r = int(row.get("r")) - 1
            for c in row.findall("m:c", NS):
                kind, v = c.get("t"), c.find("m:v", NS)
                if kind == "inlineStr":
                    text = "".join(t.text or "" for t in c.iter(f"{{{NS['m']}}}t"))
                elif v is None:
                    continue
                elif kind == "s":
                    text = shared[int(v.text)]
                else:
                    text = v.text
                cells[(r, column_index(c.get("r")))] = text
        n_rows = max(r for r, _ in cells) + 1
        n_cols = max(c for _, c in cells) + 1
        out[sh.get("name")] = [[cells.get((r, c), "") for c in range(n_cols)] for r in range(n_rows)]
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--from-file", type=Path, help="convert this copy of Dataset7.xlsx instead of downloading")
    a = ap.parse_args()
    raw = a.from_file.read_bytes() if a.from_file else download(URL)
    if sha256(raw) != SHA256:
        print(f"{FILE}: sha256 {sha256(raw)} != pinned {SHA256} ({len(raw)} bytes)", file=sys.stderr)
        return 1

    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / FILE).write_bytes(raw)
    grids = read_sheets(raw)
    files = {FILE: {"sha256": SHA256, "bytes": len(raw)}}
    for name in SHEETS:
        buf = io.StringIO()
        csv.writer(buf, lineterminator="\n").writerows(grids[name])
        data = buf.getvalue().encode()
        (OUT / f"{name}.csv").write_bytes(data)
        files[f"{name}.csv"] = {"sha256": sha256(data), "bytes": len(data),
                                "rows": len(grids[name]), "columns": len(grids[name][0])}
        print(f"wrote {name}.csv  {len(grids[name])} x {len(grids[name][0])}")
    manifest = {
        "source": {"repository": f"https://github.com/{REPO}", "commit": COMMIT, "commit_date": "2023-09-30",
                   "url": URL, "paper_doi": "10.1038/s41467-023-44231-w", "paper_pmid": "38182562",
                   "licence": "Copyright 2023 University of Florida Research Foundation, Inc. "
                              "All commercial rights reserved (repository README)."},
        "conversion": "worksheet grid cell by cell; numbers as stored in the workbook XML; no header promoted",
        "files": files,
    }
    (OUT / "MANIFEST.json").write_text(json.dumps(manifest, indent=1) + "\n")
    print(f"wrote {(OUT / 'MANIFEST.json').relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
