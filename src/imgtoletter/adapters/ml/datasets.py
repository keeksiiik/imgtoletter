"""CoMNIST Cyrillic letters: download and reading of the archive."""

import hashlib
import logging
import re
import urllib.request
import zipfile
from collections.abc import Iterator
from pathlib import Path

logger = logging.getLogger(__name__)

# CoMNIST (Gregory Vial), CC BY-SA 4.0. Pinned to a commit and verified by SHA-256.
COMNIST_URL = (
    "https://github.com/GregVial/CoMNIST/raw/"
    "3716a52d7b7571e71b347039b167ea3359d14e7e/images/Cyrillic.zip"
)
COMNIST_SHA256 = "f35b8584491c3b8991b25a82450b25868f1c2b3fe4f1e24ebad393acebd41238"
_MAX_ARCHIVE_BYTES = 150 * 1024 * 1024
_MAX_MEMBER_BYTES = 2 * 1024 * 1024
_MAX_MEMBERS = 100_000
_ESCAPED_NAME = re.compile(r"#U([0-9a-fA-F]{4})")
# Folder "I" in the archive is not part of the 33-letter Russian alphabet.
_SKIPPED_LABELS = frozenset({"I"})


def download_comnist(destination: Path) -> Path:
    """Download the CoMNIST Cyrillic archive and verify its checksum.

    Args:
        destination: File path to write the archive to.

    Returns:
        ``destination``.

    Raises:
        ValueError: If the download is too large or its checksum does not match.
    """
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = hashlib.sha256()
    size = 0
    logger.info("downloading CoMNIST from %s", COMNIST_URL)
    with (
        urllib.request.urlopen(COMNIST_URL, timeout=60) as response,
        destination.open("wb") as out,
    ):
        while chunk := response.read(1 << 20):
            size += len(chunk)
            if size > _MAX_ARCHIVE_BYTES:
                destination.unlink(missing_ok=True)
                raise ValueError("archive is larger than expected")
            digest.update(chunk)
            out.write(chunk)
    if digest.hexdigest() != COMNIST_SHA256:
        destination.unlink(missing_ok=True)
        raise ValueError("CoMNIST archive checksum mismatch")
    return destination


def _label_from_folder(folder: str) -> str:
    match = _ESCAPED_NAME.fullmatch(folder)
    return chr(int(match.group(1), 16)) if match else folder


def iter_comnist_images(archive: Path) -> Iterator[tuple[str, bytes]]:
    """Yield ``(uppercase letter, PNG bytes)`` from the CoMNIST archive, without extracting.

    Args:
        archive: Path to ``Cyrillic.zip``.

    Raises:
        ValueError: If the archive has too many or oversized members.
    """
    with zipfile.ZipFile(archive) as zf:
        infos = zf.infolist()
        if len(infos) > _MAX_MEMBERS:
            raise ValueError("archive has too many members")
        for info in infos:
            parts = info.filename.split("/")
            if info.is_dir() or len(parts) < 2 or not info.filename.endswith(".png"):
                continue
            label = _label_from_folder(parts[-2])
            if label in _SKIPPED_LABELS:
                continue
            if info.file_size > _MAX_MEMBER_BYTES:
                raise ValueError(f"member too large: {info.filename}")
            yield label, zf.read(info)
