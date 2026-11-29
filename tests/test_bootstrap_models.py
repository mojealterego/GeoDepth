"""Isolated deterministic tests of asset restoration with miniature fixtures."""
from __future__ import annotations
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from bootstrap_models import (ProvisionError, OFFICIAL_SHA256, check_file, provision,
                              restore_parts, restore_official, main)


def metadata(data: bytes) -> dict:
    return {"bytes": len(data), "sha256": hashlib.sha256(data).hexdigest()}


class Assets(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "models").mkdir()
        self.payload = b"deterministic synthetic safetensors fixture" * 3
        (self.root / "models" / "demo.parts").mkdir()
        path = self.root / "models" / "demo.parts"
        parts = []
        for i, blob in enumerate((self.payload[:50], self.payload[50:])):
            name = f"part-{i:03}.bin"
            (path / name).write_bytes(blob)
            parts.append({"name": name, "bytes": len(blob),
                "git_blob_sha1": hashlib.sha1(b"blob " + str(len(blob)).encode() + b"\0" + blob).hexdigest()})
        self.entry = {"name": "Demo", "path": "models/demo.parts", "parts": 2, **metadata(self.payload)}
        (path / "manifest.json").write_text(json.dumps({"format": "ordered-raw-parts-v1",
            "filename": "omega_geodepth_synthetic_v0.2.safetensors", "parts": parts, **metadata(self.payload)}))
        (self.root / "models" / "repository_inventory.json").write_text(json.dumps({
            "schema": "geodepth.repository-model-inventory/1", "published": [self.entry], "pending": []}))

    def test_restore_verified_and_idempotent(self):
        self.assertEqual(restore_parts(self.root, self.entry), "restored")
        path = self.root / "models" / "omega_geodepth_synthetic_v0.2.safetensors"
        self.assertEqual(path.read_bytes(), self.payload)
        self.assertEqual(restore_parts(self.root, self.entry), "already_verified")

    def test_tampered_part_rejected_atomically(self):
        part = self.root / "models/demo.parts/part-000.bin"
        part.write_bytes(b"!" + part.read_bytes()[1:])
        with self.assertRaisesRegex(ProvisionError, "hash mismatch"):
            restore_parts(self.root, self.entry)
        self.assertFalse((self.root / "models/omega_geodepth_synthetic_v0.2.safetensors").exists())

    def test_path_traversal_and_duplicates(self):
        mfile = self.root / "models/demo.parts/manifest.json"
        m = json.loads(mfile.read_text());m["parts"][0]["name"] = "../../payload"
        mfile.write_text(json.dumps(m))
        with self.assertRaisesRegex(ProvisionError, "filename"):
            restore_parts(self.root, self.entry)

    def test_existing_corruption_never_overwritten(self):
        dest = self.root / "models/omega_geodepth_synthetic_v0.2.safetensors"
        dest.write_bytes(b"bad")
        with self.assertRaisesRegex(ProvisionError, "corrupt"):
            restore_parts(self.root, self.entry)
        self.assertEqual(dest.read_bytes(), b"bad")

    def test_symlink_part_rejected(self):
        part = self.root / "models/demo.parts/part-001.bin"
        part.unlink();part.symlink_to(self.root / "models/demo.parts/part-000.bin")
        with self.assertRaisesRegex(ProvisionError, "unsafe part"):
            restore_parts(self.root, self.entry)

    def test_official_requires_actual_bytes_without_network(self):
        ent = {"name": "DA3 Small FP32", "path": "models/da3/model.safetensors", **metadata(b"test")}
        (self.root / "models/da3").mkdir()
        with patch.dict(OFFICIAL_SHA256, {"DA3 Small FP32": ent["sha256"]}):
            (self.root / "models/da3/config.json").write_bytes(b"{}")
            (self.root / "models/da3/omega_da3_manifest.json").write_text(json.dumps({"files": {"model.safetensors": ent["sha256"], "config.json": hashlib.sha256(b"{}").hexdigest()}}))
            with self.assertRaisesRegex(ProvisionError, "Missing DA3 Small"):
                restore_official(self.root, ent, source=None, allow_network=False, accept_license=False)
        self.assertFalse((self.root / ent["path"]).exists())

    def test_official_supplied_bytes_and_config_contract(self):
        model = b"fixture not real weights"
        ent = {"name": "DA3 Small FP32", "path": "models/da3/model.safetensors", **metadata(model)}
        d = self.root / "models/da3";d.mkdir()
        (d / "config.json").write_bytes(b"{}")
        (d / "omega_da3_manifest.json").write_text(json.dumps({"files": {
            "model.safetensors": ent["sha256"], "config.json": hashlib.sha256(b"{}").hexdigest()}}))
        src = self.root / "source.safetensors";src.write_bytes(model)
        with patch.dict(OFFICIAL_SHA256, {"DA3 Small FP32": ent["sha256"]}):
            self.assertEqual(restore_official(self.root, ent, source=src, allow_network=False,
                                              accept_license=False), "restored")
        self.assertTrue(check_file(d / "model.safetensors", len(model), ent["sha256"]))
        with patch.dict(OFFICIAL_SHA256, {"DA3 Small FP32": ent["sha256"]}):
            self.assertEqual(restore_official(self.root, ent, source=None, allow_network=False,
                                              accept_license=False), "already_verified")

    def test_missing_config_manifest_fail(self):
        model = b"fixture not real weights"
        ent = {"name": "DA3 Small FP32", "path": "models/da3/model.safetensors", **metadata(model)}
        d = self.root / "models/da3";d.mkdir()
        src = self.root / "source.safetensors";src.write_bytes(model)
        with patch.dict(OFFICIAL_SHA256, {"DA3 Small FP32": ent["sha256"]}):
            with self.assertRaisesRegex(ProvisionError, "config missing"):
                restore_official(self.root, ent, source=src, allow_network=False, accept_license=False)

    def test_huggingface_cache_snapshot_symlink(self):
        import types
        model = b"fake HF data"
        ent = {"name": "DA3 Small FP32", "path": "models/da3/model.safetensors", **metadata(model)}
        d = self.root / "models/da3"; d.mkdir()
        (d / "config.json").write_bytes(b"{}")
        (d / "omega_da3_manifest.json").write_text(json.dumps({"files": {
            "model.safetensors": ent["sha256"], "config.json": hashlib.sha256(b"{}").hexdigest()}}))
        def fake_hub(*, repo_id, filename, revision, cache_dir):
            self.assertEqual(repo_id, "depth-anything/DA3-SMALL")
            self.assertEqual(len(revision), 40)
            blob = Path(cache_dir) / "blobs"; blob.mkdir(parents=True)
            (blob / "payload").write_bytes(model)
            snapshot = Path(cache_dir) / "snapshot"; snapshot.mkdir()
            link = snapshot / "model.safetensors"
            link.symlink_to(blob / "payload")
            return str(link)
        with patch.dict(OFFICIAL_SHA256, {"DA3 Small FP32": ent["sha256"]}), patch.dict(sys.modules, {"huggingface_hub": types.SimpleNamespace(hf_hub_download=fake_hub)}):
            self.assertEqual(restore_official(self.root, ent, source=None, allow_network=True, accept_license=True), "restored")

    def test_official_pins_are_immutable(self):
        ent = {"name": "DA3 Small FP32", "path": "models/da3/model.safetensors", **metadata(b"bogus")}
        with self.assertRaisesRegex(ProvisionError, "trusted pin"):
            restore_official(self.root, ent, source=None, allow_network=True, accept_license=True)

    def test_provision_synthetic_only(self):
        result = provision(self.root, only="synthetic")
        self.assertEqual(result["results"]["Demo"], "restored")

    def test_cli_exit_code_on_missing_weights(self):
        self.assertEqual(main(["--root", str(self.root), "--only", "small"]), 1)


if __name__ == "__main__":
    unittest.main()
