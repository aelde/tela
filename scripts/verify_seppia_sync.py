#!/usr/bin/env python3
from __future__ import annotations

import argparse
import hashlib
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MANIFEST = ROOT / "native" / "third_party" / "seppia.sha256"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_manifest(path: Path) -> list[tuple[str, str, str]]:
    entries: list[tuple[str, str, str]] = []
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if len(parts) not in (2, 3):
            raise ValueError(f"invalid manifest line: {raw}")
        digest = parts[0]
        tela_rel = parts[1]
        seppia_rel = parts[2] if len(parts) == 3 else tela_rel.removeprefix("native/third_party/seppia/")
        entries.append((digest, tela_rel, seppia_rel))
    return entries


def main() -> int:
    ap = argparse.ArgumentParser(description="Verify 0-diff SHA-256 sync between tela and seppia.")
    ap.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    ap.add_argument("--seppia", type=Path, default=None)
    ap.add_argument("--write-manifest", action="store_true")
    args = ap.parse_args()

    entries = parse_manifest(args.manifest)
    if not entries:
        print(f"EMPTY manifest: {args.manifest}", file=sys.stderr)
        return 1
    if args.write_manifest:
        out_lines = []
        for _, tela_rel, seppia_rel in entries:
            digest = sha256_file(ROOT / tela_rel)
            out_lines.append(f"{digest}  {tela_rel}  {seppia_rel}")
        args.manifest.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        print(f"updated {args.manifest} ({len(out_lines)} files)")
        return 0

    failures = 0
    for expected, tela_rel, seppia_rel in entries:
        tela_path = ROOT / tela_rel
        if not tela_path.is_file():
            print(f"MISSING tela file: {tela_rel}", file=sys.stderr)
            failures += 1
            continue
        actual = sha256_file(tela_path)
        if actual != expected:
            print(f"SHA256 MISMATCH (tela vs manifest): {tela_rel} got={actual} expected={expected}", file=sys.stderr)
            failures += 1
        if args.seppia is not None:
            seppia_path = args.seppia / seppia_rel
            if not seppia_path.is_file():
                print(f"MISSING seppia file: {seppia_path}", file=sys.stderr)
                failures += 1
            else:
                seppia_hash = sha256_file(seppia_path)
                if seppia_hash != actual:
                    print(
                        f"DRIFT (tela vs seppia): {tela_rel} != {seppia_rel} "
                        f"({actual[:12]} vs {seppia_hash[:12]})",
                        file=sys.stderr,
                    )
                    failures += 1

    if failures:
        print(f"verify_seppia_sync FAILED ({failures} error(s))", file=sys.stderr)
        return 1
    print(f"verify_seppia_sync OK ({len(entries)} files verified)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
