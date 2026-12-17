"""Fetch credited reference photographs into Vite's public media folder.
Run from any directory: python scripts/download_aviation_photos.py
No dependencies beyond Python's standard library. No model files are modified.
"""
from pathlib import Path
from urllib.request import Request, urlopen
from tempfile import NamedTemporaryFile
import hashlib
import sys

DEST = Path(__file__).resolve().parents[1] / 'frontend' / 'public' / 'media'
PHOTOS = {
    'aircraft.jpg': ('https://upload.wikimedia.org/wikipedia/commons/1/1c/NASA_B-757_aircraft_-_EL-1999-00109.jpg', 'e69f91d8aeea1d280dcdd2c9b03078af5312f2e3'),
    'fan.jpg': ('https://upload.wikimedia.org/wikipedia/commons/2/23/CFM56_dsc04641.jpg', None),
    'engine.jpg': ('https://upload.wikimedia.org/wikipedia/commons/a/ab/Turbofan_jet_engine.jpg', '709513afefb8f21202999516542383aad5c61ddd'),
}
MAX_BYTES = 12 * 1024 * 1024


def verify(data, digest):
    if not (len(data) > 1024 and data.startswith(b'\xff\xd8') and data.endswith(b'\xff\xd9')):
        raise ValueError('Response is not a complete JPEG image')
    if digest and hashlib.sha1(data).hexdigest() != digest:
        raise ValueError('Image does not match the published file checksum')


def main():
    DEST.mkdir(parents=True, exist_ok=True)
    failures = 0
    for name, (url, digest) in PHOTOS.items():
        path = DEST / name
        temp = None
        try:
            if path.is_file():
                try:
                    verify(path.read_bytes(), digest)
                    print(f'Already installed: {path}')
                    continue
                except ValueError:
                    pass
            req = Request(url, headers={'User-Agent': 'AERON-portfolio-photo-setup/1.0 (local educational application)'})
            with urlopen(req, timeout=40) as response:
                data = response.read(MAX_BYTES + 1)
            if len(data) > MAX_BYTES:
                raise ValueError('Photo exceeds download limit')
            verify(data, digest)
            with NamedTemporaryFile(dir=DEST, delete=False) as f:
                temp = Path(f.name)
                f.write(data)
            temp.replace(path)
            print(f'Installed: {path} ({len(data):,} bytes)')
        except Exception as exc:
            failures += 1
            print(f'FAILED: {name}: {exc}\nManual download: {url}\nSave as: {path}', file=sys.stderr)
        finally:
            if temp and temp.exists():
                temp.unlink()
    return 1 if failures else 0


if __name__ == '__main__':
    sys.exit(main())
