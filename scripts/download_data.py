"""Download public SciFact files without extracting arbitrary archive paths."""
from pathlib import Path
import io, tarfile, urllib.request

ROOT = Path(__file__).resolve().parents[1]
URL = "https://scifact.s3-us-west-2.amazonaws.com/release/latest/data.tar.gz"
target = ROOT / "data/raw"
target.mkdir(parents=True, exist_ok=True)
print("Downloading the public SciFact release…")
with urllib.request.urlopen(URL, timeout=90) as response:
    data = response.read(50_000_000)
with tarfile.open(fileobj=io.BytesIO(data), mode="r:gz") as archive:
    for filename in ["corpus.jsonl", "claims_train.jsonl", "claims_dev.jsonl"]:
        member = archive.getmember("data/" + filename)
        if not member.isfile():
            raise ValueError("Expected a regular data file")
        (target / filename).write_bytes(archive.extractfile(member).read())
print("Public labeled files saved. The official hidden-label test set was not downloaded.")
