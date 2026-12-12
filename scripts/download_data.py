"""Try official archives first and use a fallback mirror for missing partitions."""
import argparse
from pathlib import Path
import re
from fnmatch import fnmatch
from shutil import copyfileobj
from urllib.request import Request, urlopen
from zipfile import BadZipFile, ZipFile
import tempfile

PHM = "https://www.phmsociety.org/sites/phmsociety.org/files/"
BASE = "2016%20PHM%20DATA%20CHALLENGE%20CMP%20"
ARCHIVES = {
    "training_and_test": [PHM + BASE + "DATA%20SET.zip",
                          "https://www.dropbox.com/s/1ihr7wkmrj7nfyw/" + BASE + "DATA%20SET.zip?dl=1"],
    "validation": [PHM + BASE + "VALIDATION%20DATA%20SET.zip"],
    "answers": [PHM + "PHM16TestValidationAnswers.zip"],
}
MIRROR = "https://codeload.github.com/akangel0307/PHM-Data-Challenge/zip/00d443e3f57379e3ad3d12c15a0738282b8210e5"
PAPERS = {
    "phm2016_cfp": "https://phmsociety.org/wp-content/uploads/2016/05/PHM16DataChallengeCFP.pdf",
    "fusion_2022": "https://www.mdpi.com/2076-3417/12/22/11478/pdf",
    "physics_2024": "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=957637",
    "sampling_2025": "https://tsapps.nist.gov/publication/get_pdf.cfm?pub_id=958452",
    "active_learning_2023": "https://www.mdpi.com/1424-8220/23/9/4392/pdf",
}
CSV_NAME = re.compile(r"CMP-(training|validation|test)-(?:[0-9]+|removalrate)\.csv", re.I)


def fetch(url, path):
    with urlopen(Request(url, headers={"User-Agent": "CMP-VM research project"}), timeout=20) as origin:
        with path.open("wb") as destination:
            copyfileobj(origin, destination)


def extract(path, root):
    """Validate ZIP CRCs and extract recognized payloads without using archive paths."""
    with ZipFile(path) as archive:
        damaged = archive.testzip()
        if damaged:
            raise ValueError(f"Bad CRC: {damaged}")
        members = {}
        for entry in archive.infolist():
            name = Path(entry.filename).name.lower()
            if CSV_NAME.fullmatch(name):
                if name in members and entry.CRC != members[name].CRC:
                    raise ValueError(f"Conflicting CSV versions in archive: {name}")
                members[name] = entry
        if not members:
            raise ValueError("No recognized CMP CSV files")
        existing = {p.name.lower() for p in root.rglob("*.csv")}
        for name, entry in members.items():
            if name not in existing:
                with archive.open(entry) as source, (root / ("CMP-" + name[4:])).open("wb") as output:
                    copyfileobj(source, output)
        return len(members)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-dir", type=Path, default=Path("data/raw"))
    parser.add_argument("--papers-dir", type=Path, default=Path("references/papers"))
    parser.add_argument("--papers", action="store_true")
    parser.add_argument("--archive", type=Path, action="append", default=[])
    args = parser.parse_args()
    args.raw_dir.mkdir(parents=True, exist_ok=True)
    args.papers_dir.mkdir(parents=True, exist_ok=True)
    log = []
    for path in args.archive:
        log.append(f"{path}: {extract(path, args.raw_dir)} recognized CSVs")
    with tempfile.TemporaryDirectory() as tmp:
        temp = Path(tmp) / "download"
        if not args.archive:
            failed = []
            for kind, urls in ARCHIVES.items():
                for url in urls:
                    try:
                        fetch(url, temp)
                        count = extract(temp, args.raw_dir)
                        log.append(f"{kind}: {count} recognized CSVs from {url}")
                        break
                    except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
                        log.append(f"{url}: {exc}")
                else:
                    failed.append(kind)
            if failed:
                try:
                    fetch(MIRROR, temp)
                    log.append(f"{MIRROR}: {extract(temp, args.raw_dir)} recognized CSVs")
                except (OSError, ValueError, RuntimeError, BadZipFile) as exc:
                    log.append(f"{MIRROR}: {exc}")
        if args.papers:
            for name, url in PAPERS.items():
                try:
                    fetch(url, temp)
                    with temp.open("rb") as stream:
                        if stream.read(5) != b"%PDF-":
                            raise ValueError("Response is not a PDF")
                    (args.papers_dir / f"{name}.pdf").write_bytes(temp.read_bytes())
                    log.append(f"Saved {name}: {url}")
                except (OSError, ValueError) as exc:
                    log.append(f"{url}: {exc}")
    missing = []
    for split in ("training", "validation", "test"):
        for suffix in ("[0-9]*.csv", "removalrate.csv"):
            pattern = f"CMP-{split}-{suffix}"
            if not any(fnmatch(path.name.lower(), pattern.lower()) for path in args.raw_dir.rglob("*.csv")):
                missing.append(pattern)
    log.append("Missing CSV patterns: " + (", ".join(missing) if missing else "none"))
    (args.raw_dir / "download.log").write_text("\n".join(log) + "\n", encoding="utf-8")
    print("\n".join(log))
    if any("training" in pattern for pattern in missing):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
