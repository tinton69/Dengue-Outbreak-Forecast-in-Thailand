"""Download case data and province boundaries into data/raw (not committed).

Sources
- Thailand Ministry of Public Health surveillance tables (DF, DHF, DSS),
  cases by province and month, one RTF file per disease per year.
- OpenDengue V1.4 temporal extract, used only as an independent cross-check.
- geoBoundaries THA ADM1 province polygons (for climate sampling points).
"""
import io
import sys
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from dengue.config import DISEASES, FIRST_YEAR, LAST_YEAR, RAW  # noqa: E402

MOH = "http://doe1.moph.go.th/surdata/y{be}/mcd_{d}_{be}.rtf"
OPENDENGUE = ("https://github.com/OpenDengue/master-repo/raw/main/data/releases/"
              "V1.4/Temporal_extract_V1_4.zip")
BOUNDARY_API = "https://www.geoboundaries.org/api/current/gbOpen/THA/ADM1/"


def fetch(url: str) -> bytes:
    for attempt in range(3):
        try:
            response = requests.get(url, timeout=120)
            response.raise_for_status()
            return response.content
        except requests.RequestException:
            if attempt == 2:
                raise


def moh_file(job):
    year, disease = job
    be = (year + 543) % 100  # Thai Buddhist year, last two digits
    target = RAW / "moh" / f"{disease}_{year}.rtf"
    if not target.exists():
        content = fetch(MOH.format(be=be, d=disease))
        if not content.startswith(b"{\\rtf"):
            raise ValueError(f"{disease} {year}: server did not return an RTF file")
        target.write_bytes(content)


def opendengue_thailand():
    target = RAW / "opendengue_v1_4_tha.csv"
    if target.exists():
        return
    with zipfile.ZipFile(io.BytesIO(fetch(OPENDENGUE))) as archive:
        name = next(n for n in archive.namelist() if n.endswith(".csv"))
        with archive.open(name) as handle, open(target, "wb") as out:
            out.write(handle.readline())
            for line in handle:
                if b'"THA"' in line:
                    out.write(line)


def boundaries():
    target = RAW / "tha_adm1.geojson"
    if not target.exists():
        meta = requests.get(BOUNDARY_API, timeout=60).json()
        target.write_bytes(fetch(meta["gjDownloadURL"]))
        (RAW / "tha_adm1_licence.txt").write_text(
            f"{meta.get('boundarySource')}\n{meta.get('boundaryLicense')}\n",
            encoding="utf-8")


def main():
    (RAW / "moh").mkdir(parents=True, exist_ok=True)
    jobs = [(y, d) for y in range(FIRST_YEAR, LAST_YEAR + 1) for d in DISEASES]
    with ThreadPoolExecutor(max_workers=4) as pool:
        others = [pool.submit(opendengue_thailand), pool.submit(boundaries)]
        list(pool.map(moh_file, jobs))
        for future in others:
            future.result()
    print(f"cases: {len(jobs)} MOH files, OpenDengue extract and boundaries in {RAW}")


if __name__ == "__main__":
    main()
