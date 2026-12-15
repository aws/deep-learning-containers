"""Unit tests for hash_suite_code.

suite_code_hash must be a deterministic, order-independent function of the
resolved file set's contents + relative paths, and must change iff a captured
file's bytes or the set membership changes.
"""

import hash_suite_code as suite_hasher
import pytest


@pytest.fixture
def repo(tmp_path, monkeypatch):
    """A fake repo root with a test-suites.yml and a small test tree."""
    (tmp_path / ".github" / "config").mkdir(parents=True)
    (tmp_path / "test" / "suitea" / "sub").mkdir(parents=True)
    (tmp_path / "test" / "suiteb").mkdir(parents=True)
    (tmp_path / "test" / "suitea" / "a.py").write_text("print('a')\n")
    (tmp_path / "test" / "suitea" / "sub" / "b.py").write_text("print('b')\n")
    (tmp_path / "test" / "suitea" / "top.ini").write_text("[x]\n")
    (tmp_path / "test" / "suiteb" / "c.py").write_text("print('c')\n")
    (tmp_path / ".github" / "config" / "test-suites.yml").write_text(
        "suites:\n"
        "  suitea:\n"
        "    skip_eligible: true\n"
        "    code_paths:\n"
        "      - test/suitea/**\n"
        "      - test/suitea/top.ini\n"
        "  suiteb:\n"
        "    skip_eligible: true\n"
        "    code_paths:\n"
        "      - test/suiteb/**\n"
        "  security:\n"
        "    skip_eligible: false\n"
        "    code_paths:\n"
        "      - test/security/**\n"
    )
    monkeypatch.setattr(suite_hasher, "REPO_ROOT", tmp_path)
    monkeypatch.setattr(suite_hasher, "CONFIG_PATH", tmp_path / suite_hasher.CONFIG_REL)
    monkeypatch.setattr(suite_hasher, "_suites", None)
    return tmp_path


def test_hash_is_deterministic(repo):
    h1 = suite_hasher.hash_suite_code("suitea")
    h2 = suite_hasher.hash_suite_code("suitea")
    assert h1 == h2
    assert h1.startswith("sha256:")


def test_hash_changes_when_a_captured_file_changes(repo):
    before = suite_hasher.hash_suite_code("suitea")
    (repo / "test" / "suitea" / "a.py").write_text("print('changed')\n")
    after = suite_hasher.hash_suite_code("suitea")
    assert before != after


def test_hash_changes_when_a_file_is_added_to_the_subtree(repo):
    before = suite_hasher.hash_suite_code("suitea")
    (repo / "test" / "suitea" / "sub" / "new.py").write_text("print('new')\n")
    after = suite_hasher.hash_suite_code("suitea")
    assert before != after


def test_hash_changes_when_a_captured_file_is_removed(repo):
    before = suite_hasher.hash_suite_code("suitea")
    (repo / "test" / "suitea" / "sub" / "b.py").unlink()
    after = suite_hasher.hash_suite_code("suitea")
    assert before != after


def test_unrelated_suite_change_does_not_affect_hash(repo):
    before = suite_hasher.hash_suite_code("suitea")
    (repo / "test" / "suiteb" / "c.py").write_text("print('unrelated')\n")
    after = suite_hasher.hash_suite_code("suitea")
    assert before == after


def test_distinct_suites_hash_differently(repo):
    assert suite_hasher.hash_suite_code("suitea") != suite_hasher.hash_suite_code("suiteb")


def test_unknown_suite_raises(repo):
    with pytest.raises(KeyError):
        suite_hasher.hash_suite_code("does-not-exist")


def test_suite_matching_no_files_raises(repo):
    with pytest.raises(ValueError):
        suite_hasher.hash_suite_code("security")


def test_is_skip_eligible(repo):
    assert suite_hasher.is_skip_eligible("suitea") is True
    assert suite_hasher.is_skip_eligible("security") is False


def test_unknown_suite_is_not_skip_eligible(repo):
    assert suite_hasher.is_skip_eligible("does-not-exist") is False


def test_moving_a_file_changes_hash(repo):
    before = suite_hasher.hash_suite_code("suitea")
    src = repo / "test" / "suitea" / "a.py"
    content = src.read_text()
    src.unlink()
    (repo / "test" / "suitea" / "renamed.py").write_text(content)
    after = suite_hasher.hash_suite_code("suitea")
    assert before != after


@pytest.fixture
def framework_repo(repo):
    """Adds a suite whose extra code paths depend on the image's framework."""
    for rel in ("common/c.sh", "base/b.sh", "train/t.py"):
        (repo / "test" / "fw" / rel).parent.mkdir(parents=True, exist_ok=True)
        (repo / "test" / "fw" / rel).write_text(f"# {rel}\n")
    (repo / ".github" / "config" / "test-suites.yml").write_text(
        "suites:\n"
        "  fw:\n"
        "    skip_eligible: true\n"
        "    code_paths:\n"
        "      - test/fw/common/**\n"
        "    framework_code_paths:\n"
        "      base: [test/fw/base/**]\n"
        "      tf/training: [test/fw/train/**]\n"
    )
    return repo


def test_framework_paths_scope_the_hash(framework_repo):
    base_before = suite_hasher.hash_suite_code("fw", "base")
    other_before = suite_hasher.hash_suite_code("fw", "other")
    (framework_repo / "test" / "fw" / "base" / "b.sh").write_text("# changed\n")
    assert suite_hasher.hash_suite_code("fw", "base") != base_before
    assert suite_hasher.hash_suite_code("fw", "other") == other_before


def test_common_paths_are_in_every_framework_hash(framework_repo):
    before = {fw: suite_hasher.hash_suite_code("fw", fw) for fw in ("base", "other")}
    (framework_repo / "test" / "fw" / "common" / "c.sh").write_text("# changed\n")
    for fw, h in before.items():
        assert suite_hasher.hash_suite_code("fw", fw) != h


def test_framework_job_type_key(framework_repo):
    training = suite_hasher.hash_suite_code("fw", "tf", "training")
    inference = suite_hasher.hash_suite_code("fw", "tf", "inference")
    (framework_repo / "test" / "fw" / "train" / "t.py").write_text("# changed\n")
    assert suite_hasher.hash_suite_code("fw", "tf", "training") != training
    assert suite_hasher.hash_suite_code("fw", "tf", "inference") == inference


def test_no_framework_hashes_every_path(framework_repo):
    before = suite_hasher.hash_suite_code("fw")
    (framework_repo / "test" / "fw" / "train" / "t.py").write_text("# changed\n")
    assert suite_hasher.hash_suite_code("fw") != before
