"""Check every file under data/ against data/MANIFEST.json.

    .venv/bin/python data/verify_manifest.py

Exits 0 when every hash, byte count and dimension matches and no pinned file is missing or
extra. Exits 1 otherwise, naming each disagreement. A changed hash makes every stored result
computed from that file a prior, not evidence.
"""

from __future__ import annotations

import json
import sys

from build_manifest import MANIFEST_PATH, build


def main() -> int:
    if not MANIFEST_PATH.exists():
        print(f"missing {MANIFEST_PATH}; run data/build_manifest.py", file=sys.stderr)
        return 1
    stored = json.loads(MANIFEST_PATH.read_text())
    current = build()

    problems: list[str] = []
    stored_files = stored["files"]
    current_files = current["files"]

    for name in sorted(set(stored_files) - set(current_files)):
        problems.append(f"missing: {name}")
    for name in sorted(set(current_files) - set(stored_files)):
        problems.append(f"not in manifest: {name}")
    for name in sorted(set(stored_files) & set(current_files)):
        for field in ("sha256", "bytes", "dimensions"):
            if stored_files[name].get(field) != current_files[name].get(field):
                problems.append(
                    f"{name}: {field} {stored_files[name].get(field)!r} -> "
                    f"{current_files[name].get(field)!r}"
                )

    if stored["manifest_hash"] != current["manifest_hash"]:
        problems.append(
            f"manifest_hash {stored['manifest_hash']} -> {current['manifest_hash']}"
        )

    if problems:
        print(f"data/ disagrees with MANIFEST.json in {len(problems)} places:", file=sys.stderr)
        for problem in problems:
            print(f"  {problem}", file=sys.stderr)
        return 1

    print(f"data/ matches MANIFEST.json: {current['n_files']} files, "
          f"manifest_hash {current['manifest_hash']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
