"""perturb-c: retrieve and pin BioModels SBML files under runs/perturb-c/models/.

    .venv/bin/python -m srcontrol.perturb_c_models_pin fetch <model_id ...>
    .venv/bin/python -m srcontrol.perturb_c_models_pin verify

fetch: for each model, read the BioModels file listing
(https://www.ebi.ac.uk/biomodels/model/files/<id>?format=json) and the model record
(https://www.ebi.ac.uk/biomodels/<id>?format=json), download the main SBML file
(https://www.ebi.ac.uk/biomodels/model/download/<id>?filename=<main file name>), check its sha256
against the listing's sha256sum, write runs/perturb-c/models/<id>.xml (read-only, mode 0444), and
record URL, sha256, bytes, retrieval time, curation status and the comparison with set_01's cached
copy in runs/perturb-c/models/PROVENANCE.json. A file already pinned is not overwritten. Then
rewrite runs/perturb-c/models/MANIFEST.json (sha256 and bytes per file, manifest_hash = sha256 of
the canonical JSON of the per-file block).

verify: recompute every file's sha256 and bytes against MANIFEST.json and the manifest_hash;
print 'manifest_hash <hex>' and exit 0 when all agree, 1 otherwise. verify() is importable.
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import http.client
import json
import urllib.error
import os
import stat
import sys
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "runs/perturb-c/models"
PROVENANCE = MODELS_DIR / "PROVENANCE.json"
MANIFEST = MODELS_DIR / "MANIFEST.json"
SET01_CACHE = Path("/Users/timothy.sego/PycharmProjects/res-2026-symb-regr/set_01/analysis/selection/_cache")
BASE = "https://www.ebi.ac.uk/biomodels"


def sha256_bytes(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def _get(url: str) -> tuple[bytes, str]:
    """GET with up to 4 attempts (a truncated chunked transfer raises and is retried)."""
    req = urllib.request.Request(url, headers={"User-Agent": "perturb-c-models-pin"})
    last = None
    for _ in range(4):
        try:
            with urllib.request.urlopen(req, timeout=120) as resp:
                return resp.read(), resp.geturl()
        except (http.client.HTTPException, urllib.error.URLError, OSError) as exc:
            last = exc
            print(f"retry after {type(exc).__name__}: {url}")
    raise RuntimeError(f"GET failed after 4 attempts: {url}: {last!r}")


def _manifest_hash(files: dict) -> str:
    return sha256_bytes(json.dumps(files, sort_keys=True, separators=(",", ":")).encode())


def write_manifest() -> dict:
    files = {}
    for p in sorted(MODELS_DIR.glob("*.xml")):
        b = p.read_bytes()
        files[p.name] = {"sha256": sha256_bytes(b), "bytes": len(b)}
    out = {"note": "sha256 and bytes of every SBML file pinned under runs/perturb-c/models/; "
                   "manifest_hash = sha256 of the canonical JSON (sorted keys, no spaces) of 'files'. "
                   "Check with: .venv/bin/python -m srcontrol.perturb_c_models_pin verify",
           "files": files, "manifest_hash": _manifest_hash(files)}
    MANIFEST.write_text(json.dumps(out, indent=2) + "\n")
    return out


def verify() -> dict:
    man = json.loads(MANIFEST.read_text())
    problems = []
    on_disk = sorted(p.name for p in MODELS_DIR.glob("*.xml"))
    if on_disk != sorted(man["files"]):
        problems.append(f"file set differs: disk {on_disk} manifest {sorted(man['files'])}")
    for name, rec in man["files"].items():
        p = MODELS_DIR / name
        if not p.exists():
            problems.append(f"{name}: missing")
            continue
        b = p.read_bytes()
        if sha256_bytes(b) != rec["sha256"] or len(b) != rec["bytes"]:
            problems.append(f"{name}: sha256 or bytes differ")
    if _manifest_hash(man["files"]) != man["manifest_hash"]:
        problems.append("manifest_hash differs from recomputed value")
    return {"exit_code": 1 if problems else 0, "manifest_hash": man["manifest_hash"],
            "problems": problems}


def fetch(model_ids: list[str]) -> None:
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    prov = json.loads(PROVENANCE.read_text()) if PROVENANCE.exists() else {
        "note": "Retrieval provenance for SBML files pinned by perturb-c. Each file is the "
                "model's main SBML file as listed by the BioModels files API, unmodified.",
        "script": "srcontrol/perturb_c_models_pin.py", "models": {}}
    for mid in model_ids:
        dest = MODELS_DIR / f"{mid}.xml"
        if dest.exists():
            print(f"{mid}: already pinned, not overwritten")
            continue
        listing_url = f"{BASE}/model/files/{mid}?format=json"
        listing = json.loads(_get(listing_url)[0])
        main = listing["main"][0]
        record_url = f"{BASE}/{mid}?format=json"
        record = json.loads(_get(record_url)[0])
        url = f"{BASE}/model/download/{mid}?" + urllib.parse.urlencode(
            {"filename": main["name"]}, quote_via=urllib.parse.quote)
        when = _dt.datetime.now(_dt.timezone.utc).astimezone()
        raw, final_url = _get(url)
        digest = sha256_bytes(raw)
        listed = main.get("sha256sum")
        if listed and listed != digest:
            raise SystemExit(f"{mid}: downloaded sha256 {digest} differs from listed {listed}")
        if not raw.lstrip().startswith(b"<?xml") and b"<sbml" not in raw[:2000]:
            raise SystemExit(f"{mid}: download is not SBML (first bytes {raw[:40]!r})")
        dest.write_bytes(raw)
        os.chmod(dest, stat.S_IRUSR | stat.S_IRGRP | stat.S_IROTH)
        cache = SET01_CACHE / f"{mid}.xml"
        cache_sha = sha256_bytes(cache.read_bytes()) if cache.exists() else None
        curation = record.get("curationStatus")
        prov["models"][mid] = {
            "url": url, "final_url": final_url, "main_file_name": main["name"],
            "sha256": digest, "bytes": len(raw), "listed_sha256": listed,
            "listed_bytes": int(main["fileSize"]) if main.get("fileSize") else None,
            "retrieved": when.isoformat(timespec="seconds"),
            "curation_status": curation,
            "model_record_url": record_url, "files_listing_url": listing_url,
            "name": record.get("name"),
            "set01_cache_path": str(cache), "set01_cache_sha256": cache_sha,
            "equal_to_set01_cache": cache_sha == digest if cache_sha else None,
        }
        print(f"{mid}: {len(raw)} bytes sha256 {digest} curation {curation} "
              f"equal_to_set01_cache {prov['models'][mid]['equal_to_set01_cache']}")
        PROVENANCE.write_text(json.dumps(prov, indent=2) + "\n")
    man = write_manifest()
    print(f"manifest_hash {man['manifest_hash']}")


def main(argv: list[str] | None = None) -> int:
    args = sys.argv[1:] if argv is None else argv
    if not args or args[0] not in ("fetch", "verify"):
        raise SystemExit(__doc__)
    if args[0] == "fetch":
        fetch(args[1:])
        return 0
    res = verify()
    for p in res["problems"]:
        print(p)
    print(f"manifest_hash {res['manifest_hash']}")
    return res["exit_code"]


if __name__ == "__main__":
    raise SystemExit(main())
