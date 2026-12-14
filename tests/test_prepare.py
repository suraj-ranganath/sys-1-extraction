from hashlib import sha256

import pytest

from sys1.prepare import check


def test_manifest_checks_count_and_contents_without_overwriting(tmp_path):
    path = tmp_path / "synthetic.jsonl"
    path.write_bytes(b'{"x":1}\n')
    digest = sha256(path.read_bytes()).hexdigest()
    check(path, {"examples": 1, "sha256": digest})
    for count, fingerprint in [(2, digest), (1, "f" * 64)]:
        with pytest.raises(ValueError, match="differs"):
            check(path, {"examples": count, "sha256": fingerprint})
    assert sha256(path.read_bytes()).hexdigest() == digest
