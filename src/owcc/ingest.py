"""Take over the CM SAF orders downloaded from the data server.

Each order is a flat tar archive of monthly NetCDF files. The archive is copied
to data/raw/cmsaf, entered in the manifest and unpacked into its own folder.

Usage: python -m owcc.ingest FOLDER_WITH_ARCHIVES
"""

from __future__ import annotations

import hashlib
import shutil
import sys
import tarfile
from pathlib import Path

from owcc.download import RAW, ROOT, done, record

INTERIM = ROOT / "data" / "interim" / "hoaps"

# order number -> product code of HOAPS 4.0
ORDERS = {"ORD73117": "PRE", "ORD73118": "EVA", "ORD73119": "LHF", "ORD73120": "SWS"}

# checksums as stated in the delivery e-mails (only those received so far)
STATED_MD5 = {"ORD73120": "2dfeb4f3941cfc43d0c974a5d0881587"}


def md5(path: Path) -> str:
    digest = hashlib.md5()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def ingest(source: Path, order: str, code: str) -> int:
    name = f"cmsaf/{order}.tar"
    if not done(name):
        incoming = source / f"{order}.tar"
        if order in STATED_MD5 and md5(incoming) != STATED_MD5[order]:
            raise ValueError(f"{order}: MD5 differs from the delivery e-mail")
        (RAW / "cmsaf").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(incoming, RAW / name)
        record(name, RAW / name, f"CM SAF order {order}, HOAPS 4.0 {code}", None)
    target = INTERIM / code
    target.mkdir(parents=True, exist_ok=True)
    with tarfile.open(RAW / name) as archive:
        members = archive.getmembers()
        if not all(m.isfile() and Path(m.name).name == m.name for m in members):
            raise ValueError(f"{order}: unexpected entry in the archive")
        archive.extractall(target, members=members, filter="data")
    return len(members)


def main(argv: list[str]) -> int:
    source = Path(argv[0])
    for order, code in ORDERS.items():
        print(f"{order} {code}: {ingest(source, order, code)} files", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
