"""Download the data deposit and the public validation datasets (``simventurebench fetch-data``).

Every file is checked against a SHA-256 shipped with the package before it is used:
the deposit's archives against ``deposit_archives.sha256``, the validation datasets
against the hashes their validation runners were designed on.
"""
from __future__ import annotations

import hashlib
import logging
import shutil
import tempfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

from simventurebench import paths

LOG = logging.getLogger("fetch")

#: Zenodo record of the data deposit, doi:10.5281/zenodo.25202702 (downloads work once it is published).
DEPOSIT_RECORD: int | None = 25202702
ARCHIVE_LIST = Path(__file__).with_name("deposit_archives.sha256")
ZENODO, SANDBOX = "zenodo.org", "sandbox.zenodo.org"
FILE_URL = "https://{host}/api/records/{record}/files/{name}/content"
READ_TIMEOUT_S = 60  # a stalled connection fails instead of hanging


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def archive_list() -> dict[str, str]:
    """Deposit file name -> SHA-256, archives first, so MANIFEST.sha256 lands last."""
    if not ARCHIVE_LIST.exists():
        raise SystemExit("no data deposit is registered in this version of the package")
    entries = dict(reversed(line.split("  ", 1)) for line in ARCHIVE_LIST.read_text().splitlines() if line)
    return dict(sorted(entries.items(), key=lambda item: (not item[0].endswith(".zip"), item[0])))


def obtain(name: str, url: str | None, local: Path | None, scratch: Path, expected: str) -> Path:
    """Copy ``name`` from ``local`` or download it from ``url`` into ``scratch``, and check it."""
    target = scratch / name
    if local is not None:
        shutil.copyfile(local / name, target)
    else:
        LOG.info("downloading %s", url)
        request = urllib.request.Request(url, headers={"User-Agent": "simventurebench-fetch"})
        try:
            with urllib.request.urlopen(request, timeout=READ_TIMEOUT_S) as response, open(target, "wb") as handle:
                shutil.copyfileobj(response, handle)
        except (urllib.error.URLError, TimeoutError, ConnectionError) as error:  # HTTPError is a URLError
            raise SystemExit(f"{name}: the download from {url} failed ({error}). Check the network, and that "
                             "the Zenodo record is published; nothing of it was used") from error
    if sha256(target) != expected:
        raise SystemExit(f"{name}: SHA-256 differs from the published file; nothing of it was used")
    return target


def fetch_deposit(record: int | None, sandbox: bool, local: Path | None, force: bool) -> None:
    """Extract the deposit into ``paths.RESULTS``."""
    if (paths.RESULTS / "MANIFEST.sha256").exists() and not force:
        raise SystemExit(f"the deposit is already in {paths.RESULTS}; --force extracts it again over it")
    if local is None and record is None:
        raise SystemExit("the deposit's Zenodo record is not published yet: give --record or --from")
    missing = [name for name in archive_list() if local is not None and not (local / name).is_file()]
    if missing:
        raise SystemExit(f"{local} lacks {', '.join(missing)}; nothing was extracted")
    host = SANDBOX if sandbox else ZENODO
    with tempfile.TemporaryDirectory() as scratch:
        for name, expected in archive_list().items():
            url = None if local else FILE_URL.format(host=host, record=record, name=name)
            path = obtain(name, url, local, Path(scratch), expected)
            paths.RESULTS.mkdir(parents=True, exist_ok=True)  # only once a file passed its check
            if path.suffix == ".zip":
                with zipfile.ZipFile(path) as bundle:
                    bundle.extractall(paths.RESULTS)
            else:
                shutil.copyfile(path, paths.RESULTS / name)
            path.unlink()
            LOG.info("%-20s ok", name)
    LOG.info("deposit in %s; check it with 'simventurebench verify --runs'", paths.RESULTS)


def validation_files() -> list[tuple[int, str, Path, str]]:
    """(Zenodo record, file name, local path, SHA-256) of each validation dataset file."""
    from simventurebench.runners import validate_aalborg as aalborg
    from simventurebench.runners import validate_aalto as aalto
    files = [(aalto.ZENODO_RECORD, name, aalto.DATA_DIR / name, digest) for name, digest in aalto.SHA256.items()]
    files.append((aalborg.ZENODO_RECORD, aalborg.DATA_FILE.name, aalborg.DATA_FILE, aalborg.SHA256))
    return files


def fetch_validation() -> None:
    """Download the Aalto and Aalborg datasets into ``paths.VALIDATION_DATA``."""
    for record, name, target, expected in validation_files():
        if target.exists() and sha256(target) == expected:
            LOG.info("%-40s already there", name)
            continue
        target.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory() as scratch:
            url = FILE_URL.format(host=ZENODO, record=record, name=name)
            shutil.move(obtain(name, url, None, Path(scratch), expected), target)
        LOG.info("%-40s ok", name)
