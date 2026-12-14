"""ArtifactStore: atomic publication and verification of stage outputs.

Every output is written to a temporary file and renamed into place, so a
crash never leaves a half-written artifact. The store records the SHA-256,
size and schema version of each file in a manifest, and can later confirm
that a saved output is still the file that was published.
"""
from datetime import datetime, timezone
import json
import os
import time

from .common import compact, sha256_bytes, sha256_file

SCHEMA_VERSION = 1
MANIFEST = "artifacts/pipeline/artifact-manifest.json"
REPLACE_WAIT_SECONDS = 5.0  # how long atomic_write waits for another program to close the file


def atomic_write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    with open(temporary, "wb") as handle:
        handle.write(data)
        handle.flush()
        os.fsync(handle.fileno())
    # On Windows a file cannot be replaced while another program has it open, for example the
    # workbench reading the checkpoints for its status page. Such a read lasts milliseconds,
    # so the replacement waits and tries again instead of failing the stage.
    deadline, pause = time.monotonic() + REPLACE_WAIT_SECONDS, 0.01
    while True:
        try:
            os.replace(temporary, path)
            return
        except PermissionError:
            if time.monotonic() >= deadline:
                temporary.unlink(missing_ok=True)
                raise
            time.sleep(pause)
            pause = min(pause * 2, 0.2)


class ArtifactStore:
    def __init__(self, root):
        self.root = root
        self.manifest_path = root / MANIFEST
        self._entries = {}
        if self.manifest_path.exists():
            self._entries = json.loads(self.manifest_path.read_text(encoding="utf-8")).get("artifacts", {})
        self._stage = None
        self._published = []

    def path(self, relative):
        return self.root / relative

    def exists(self, relative):
        return self.path(relative).is_file()

    def begin(self, stage):
        """Start collecting the outputs of one stage."""
        self._stage = stage
        self._published = []

    def published(self):
        return list(self._published)

    def publish_bytes(self, relative, data):
        atomic_write(self.path(relative), data)
        self._entries[relative] = {
            "sha256": sha256_bytes(data), "bytes": len(data), "schema_version": SCHEMA_VERSION,
            "stage": self._stage, "published_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        }
        if relative not in self._published:
            self._published.append(relative)
        self._save()
        return self._entries[relative]["sha256"]

    def publish_json(self, relative, value):
        return self.publish_bytes(relative, compact(value).encode("utf-8"))

    def publish_text(self, relative, text):
        return self.publish_bytes(relative, text.encode("utf-8"))

    def fingerprint(self, relative):
        """Hash of a file as it is on disk now, or 'absent'."""
        path = self.path(relative)
        return sha256_file(path) if path.is_file() else "absent"

    def verify(self, relative):
        """Check a published output against its manifest entry."""
        entry = self._entries.get(relative)
        if entry is None:
            return False, f"{relative} is not in the artifact manifest"
        path = self.path(relative)
        if not path.is_file():
            return False, f"{relative} is missing"
        if entry.get("schema_version") != SCHEMA_VERSION:
            return False, f"{relative} has schema version {entry.get('schema_version')}, expected {SCHEMA_VERSION}"
        if sha256_file(path) != entry["sha256"]:
            return False, f"{relative} does not match its recorded hash"
        return True, "verified"

    def entry(self, relative):
        return self._entries.get(relative)

    def _save(self):
        payload = {"schema_version": SCHEMA_VERSION, "artifacts": dict(sorted(self._entries.items()))}
        atomic_write(self.manifest_path, json.dumps(payload, indent=1).encode("utf-8"))
