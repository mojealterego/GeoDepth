"""Restore GeoDepth model weights deterministically from Git blobs or official HF.

No implicit network calls. The expected sizes and digests come from the tracked
models/repository_inventory.json, not from an untrusted download response.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
from typing import Any, Callable

OFFICIAL_SHA256 = {
    "DA3 Small FP32": "364492e38a3a06d221ac75da7f6621ada3f2361cd24fde11ba79091e9f40efcf",
    "DA3 Base FP32": "e01067dc1659613083d9145a9a2547ccdbe6ccbbf83c4fe7b3e8a4e2bdae78b5",
}
REVISIONS = {
    "DA3 Small FP32": ("depth-anything/DA3-SMALL", "e08cab65ca0ec38e7826075418411ab90cab4da3"),
    "DA3 Base FP32": ("depth-anything/DA3-BASE", "6544606276a24280a81c2e8d6af456870ff34f4e"),
}
CHUNK = 1024 * 1024
PART_NAME = re.compile(r"part-[0-9]{3}\.bin\Z")
HEX64 = re.compile(r"[0-9a-f]{64}\Z")
HEX40 = re.compile(r"[0-9a-f]{40}\Z")


class ProvisionError(RuntimeError):
    """Invalid or unavailable model asset; never use this as a fallback to a fake model."""


def file_digest(path: Path, algorithm: str = "sha256") -> str:
    digest = hashlib.new(algorithm)
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK), b""):
            digest.update(chunk)
    return digest.hexdigest()


def check_file(path: Path, expected_bytes: int, expected_sha256: str) -> bool:
    if path.is_symlink():
        raise ProvisionError(f"Unsafe symlink: {path}")
    if not path.is_file():
        return False
    if path.stat().st_size != expected_bytes or file_digest(path) != expected_sha256:
        raise ProvisionError(f"Existing model is corrupt; refusing overwrite: {path}")
    return True


def _metadata(entry: dict[str, Any]) -> tuple[int, str]:
    size = entry.get("bytes")
    digest = entry.get("sha256")
    if type(size) is not int or not 1 <= size <= 10**10 or not isinstance(digest, str) or not HEX64.fullmatch(digest):
        raise ProvisionError("Invalid inventory metadata")
    return size, digest


def _atomic_verified_write(dest: Path, expected_bytes: int, expected_sha: str,
                           writer: Callable[[Any], None]) -> str:
    if dest.parent.is_symlink() or not dest.parent.is_dir():
        raise ProvisionError(f"Unsafe destination parent: {dest.parent}")
    if check_file(dest, expected_bytes, expected_sha):
        return "already_verified"
    tmp: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(dir=dest.parent, prefix=".geodepth-", delete=False) as out:
            tmp = Path(out.name)
            writer(out)
            out.flush()
            os.fsync(out.fileno())
        if tmp.stat().st_size != expected_bytes or file_digest(tmp) != expected_sha:
            raise ProvisionError(f"Result checksum mismatch: {dest.name}")
        if dest.exists() or dest.is_symlink():
            raise ProvisionError(f"Concurrent write detected: {dest}")
        os.link(tmp, dest)  # no replacement if another worker won the race
        return "restored"
    finally:
        if tmp is not None:
            tmp.unlink(missing_ok=True)


def restore_parts(root: Path, entry: dict[str, Any]) -> str:
    expected_bytes, expected_sha = _metadata(entry)
    source = root / entry["path"]
    if source.is_symlink() or not source.is_dir() or not source.resolve().is_relative_to(root.resolve()):
        raise ProvisionError("Unsafe or missing parts directory")
    manifest_file = source / "manifest.json"
    if manifest_file.is_symlink() or manifest_file.stat().st_size > 128_000:
        raise ProvisionError("Unsafe or oversized part manifest")
    manifest = json.loads(manifest_file.read_text("utf8"))
    if manifest.get("format") != "ordered-raw-parts-v1" or not isinstance(manifest.get("parts"), list):
        raise ProvisionError("Invalid part manifest format")
    if (manifest.get("bytes"), manifest.get("sha256"), len(manifest["parts"])) != (expected_bytes, expected_sha, entry["parts"]):
        raise ProvisionError("Part manifest differs from repository inventory")
    filename = manifest.get("filename")
    if not isinstance(filename, str) or filename not in {"omega_geodepth_synthetic_v0.1.safetensors", "omega_geodepth_synthetic_v0.1.torchscript.pt", "omega_geodepth_synthetic_v0.2.safetensors", "omega_geodepth_synthetic_v0.2.torchscript.pt"}:
        raise ProvisionError("Unapproved restored filename")
    dest = root / "models" / filename
    if check_file(dest, expected_bytes, expected_sha):
        return "already_verified"
    names: set[str] = set()
    def writer(out: Any) -> None:
        for item in manifest["parts"]:
            name = item.get("name")
            if not isinstance(name, str) or not PART_NAME.fullmatch(name) or name in names:
                raise ProvisionError("Invalid/duplicate part filename")
            names.add(name)
            part = source / name
            if part.is_symlink() or not part.is_file():
                raise ProvisionError(f"Missing or unsafe part: {name}")
            size = item.get("bytes")
            sha1 = item.get("git_blob_sha1")
            if type(size) is not int or not 1 <= size <= CHUNK or not isinstance(sha1, str) or not HEX40.fullmatch(sha1):
                raise ProvisionError("Invalid part metadata")
            data = part.read_bytes()
            if len(data) != size or hashlib.sha1(b"blob " + str(size).encode() + b"\0" + data).hexdigest() != sha1:
                raise ProvisionError(f"Git blob hash mismatch: {name}")
            if "sha256" in item and hashlib.sha256(data).hexdigest() != item["sha256"]:
                raise ProvisionError(f"Part SHA-256 mismatch: {name}")
            out.write(data)
    return _atomic_verified_write(dest, expected_bytes, expected_sha, writer)


def restore_official(root: Path, entry: dict[str, Any], *, source: Path | None,
                     allow_network: bool, accept_license: bool) -> str:
    size, digest = _metadata(entry)
    if entry["name"] not in OFFICIAL_SHA256 or digest != OFFICIAL_SHA256[entry["name"]]:
        raise ProvisionError("Official SHA-256 does not match trusted pin")
    destination = root / entry["path"]
    if not destination.resolve(strict=False).is_relative_to((root / "models").resolve()) or destination.name != "model.safetensors":
        raise ProvisionError("Unexpected official weight destination")
    # Validate manifest/config before allocating hundreds of MB or publishing a new file.
    config = destination.parent / "config.json"
    if config.is_symlink() or not config.is_file():
        raise ProvisionError("DA3 config missing")
    local_manifest = destination.parent / "omega_da3_manifest.json"
    if local_manifest.is_symlink() or not local_manifest.is_file():
        raise ProvisionError("DA3 manifest missing")
    contract = json.loads(local_manifest.read_text("utf8"))
    if contract.get("files", {}).get("model.safetensors") != digest:
        raise ProvisionError("DA3 registered manifest differs from pinned checksum")
    for filename, expected in contract["files"].items():
        if filename == "model.safetensors":
            continue
        path = destination.parent / filename
        if path.is_symlink() or not path.is_file() or file_digest(path) != expected:
            raise ProvisionError(f"DA3 {filename} invalid")
    if check_file(destination, size, digest):
        return "already_verified"
    downloaded = False
    if source is None:
        if not allow_network or not accept_license:
            raise ProvisionError(f"Missing {entry['name']}; use --allow-network --accept-license or supply local file")
        try:
            from huggingface_hub import hf_hub_download
        except ImportError as exc:
            raise ProvisionError("Install optional dependency: pip install huggingface_hub") from exc
        repo_id, revision = REVISIONS[entry["name"]]
        cache = root / ".cache" / "hf-models"
        cache.mkdir(parents=True, exist_ok=True)
        source = Path(hf_hub_download(repo_id=repo_id, filename="model.safetensors",
                                      revision=revision, cache_dir=str(cache)))
        # Hugging Face snapshot paths are normally symlinks into its own cache.
        # Resolve only internally generated paths, and forbid escaping the cache.
        source = source.resolve(strict=True)
        if not source.is_relative_to(cache.resolve(strict=True)):
            raise ProvisionError("HF cache path escaped its trusted directory")
        downloaded = True
    if (not downloaded and source.is_symlink()) or not source.is_file() or source.stat().st_size != size:
        raise ProvisionError(f"Source weight missing/wrong size: {entry['name']}")
    if file_digest(source) != digest:
        raise ProvisionError(f"Source checksum mismatch: {entry['name']}")
    result = _atomic_verified_write(destination, size, digest, lambda out: _stream_copy(source, out))
    return result


def _stream_copy(src: Path, out: Any) -> None:
    with src.open("rb") as handle:
        shutil.copyfileobj(handle, out, CHUNK)


def provision(root: Path, *, only: str = "all", small: Path | None = None,
              base: Path | None = None, allow_network: bool = False,
              accept_license: bool = False) -> dict[str, Any]:
    root = Path(root).absolute()
    if root.is_symlink() or not root.is_dir():
        raise ProvisionError("Unsafe repository root")
    inventory = root / "models" / "repository_inventory.json"
    if inventory.is_symlink() or not inventory.is_file():
        raise ProvisionError("Missing repository inventory")
    document = json.loads(inventory.read_text("utf8"))
    if document.get("schema") != "geodepth.repository-model-inventory/1":
        raise ProvisionError("Unexpected inventory schema")
    results: dict[str, str] = {}
    if only in ("all", "synthetic"):
        for entry in document["published"]:
            results[entry["name"]] = restore_parts(root, entry)
    if only in ("all", "small", "base"):
        names = ("DA3 Small FP32", "DA3 Base FP32") if only == "all" else (("DA3 Small FP32",) if only == "small" else ("DA3 Base FP32",))
        for name in names:
            matches = [x for x in document["pending"] if x.get("name") == name]
            if len(matches) != 1 or name not in REVISIONS:
                raise ProvisionError(f"Missing official inventory entry: {name}")
            results[name] = restore_official(root, matches[0], source=small if name.endswith("Small FP32") else base,
                                             allow_network=allow_network, accept_license=accept_license)
    return {"schema": "geodepth.provision-result/1", "results": results,
            "note": "The derived FP16/AQ4/AQ6 profiles remain separate assets; no false completion claimed."}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Restore GeoDepth model bytes; verify each SHA-256")
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--only", choices=("all", "synthetic", "small", "base"), default="all")
    parser.add_argument("--small-file", type=Path)
    parser.add_argument("--base-file", type=Path)
    parser.add_argument("--allow-network", action="store_true")
    parser.add_argument("--accept-license", action="store_true")
    args = parser.parse_args(argv)
    try:
        result = provision(args.root, only=args.only, small=args.small_file, base=args.base_file,
                           allow_network=args.allow_network, accept_license=args.accept_license)
        print(json.dumps(result, indent=2))
        return 0
    except (ProvisionError, OSError, ValueError, KeyError) as exc:
        print(json.dumps({"error": type(exc).__name__, "detail": str(exc)}), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
