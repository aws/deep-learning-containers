"""Tests for scripts/ci/autocurrency/readme_highlights.py and the docs-pr.sh helpers."""

import importlib.util
import subprocess
from datetime import date
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]
SCRIPT = REPO / "scripts/ci/autocurrency/readme_highlights.py"
DOCS_PR = REPO / "scripts/ci/autocurrency/docs-pr.sh"

spec = importlib.util.spec_from_file_location("readme_highlights", SCRIPT)
readme_highlights = importlib.util.module_from_spec(spec)
spec.loader.exec_module(readme_highlights)

GALLERY = "https://gallery.ecr.aws/deep-learning-containers"

README = f"""\
# Title

### 🚀 Release Highlights

| Date | Release | Highlights |
| --- | --- | --- |
| 2026/12/15 | [vLLM Server v2.11 (AL2023)]({GALLERY}/vllm) | vLLM 0.35.0. |
| 2026/12/08 | Scikit-learn 1.9-0 (AL2023) | protobuf 5.29.6. |
| 2026/11/10 | [SGLang 0.5.9 (Ubuntu)]({GALLERY}/sglang) | Old. |

[Subscribe](https://example.com) to get notified.
"""


def highlights_table(text: str) -> list[str]:
    lines = text.splitlines()
    first = next(
        i
        for i in range(lines.index(readme_highlights.HEADING), len(lines))
        if lines[i].startswith("|")
    )
    end = next(
        i for i in range(first, len(lines) + 1) if i == len(lines) or not lines[i].startswith("|")
    )
    return lines[first:end]


def table_rows(text: str) -> list[list[str]]:
    return [readme_highlights.split_row(line) for line in highlights_table(text)[2:]]


def test_adds_row_newest_first_and_prunes_old_rows():
    out = readme_highlights.update(
        README, "2026/12/17", "vLLM 0.36.0 (Ubuntu)", f"{GALLERY}/vllm", "Python 3.14, CUDA 13.2."
    )
    rows = table_rows(out)
    assert rows[0] == [
        "2026/12/17",
        f"[vLLM 0.36.0 (Ubuntu)]({GALLERY}/vllm)",
        "Python 3.14, CUDA 13.2.",
    ]
    assert [r[0] for r in rows] == ["2026/12/17", "2026/12/15", "2026/12/08"]
    assert "SGLang 0.5.9" not in out
    assert out.startswith("# Title\n\n### 🚀 Release Highlights\n\n|")
    assert out.endswith("\n\n[Subscribe](https://example.com) to get notified.\n")


def test_adding_a_row_drops_the_bottom_row():
    out = readme_highlights.update(
        README, "2026/12/09", "vLLM 0.36.0 (Ubuntu)", f"{GALLERY}/vllm", "x"
    )
    assert [r[0] for r in table_rows(out)] == ["2026/12/15", "2026/12/09", "2026/12/08"]
    assert "SGLang 0.5.9" not in out


def test_existing_release_is_not_added_twice():
    once = readme_highlights.update(
        README, "2026/12/17", "vLLM 0.36.0 (Ubuntu)", f"{GALLERY}/vllm", "x"
    )
    # The second platform's job may run on a later date.
    twice = readme_highlights.update(
        once, "2026/12/18", "vLLM 0.36.0 (Ubuntu)", f"{GALLERY}/vllm", "y"
    )
    assert [r[1] for r in table_rows(twice)].count(f"[vLLM 0.36.0 (Ubuntu)]({GALLERY}/vllm)") == 1


def test_columns_are_padded_to_the_widest_cell():
    out = readme_highlights.update(
        README, "2026/12/17", "vLLM 0.36.0 (Ubuntu)", f"{GALLERY}/vllm", "x"
    )
    table = highlights_table(out)
    assert len({len(line) for line in table}) == 1
    assert set(table[1].replace("|", "").replace(" ", "")) == {"-"}


def test_row_without_public_registry_has_no_link():
    out = readme_highlights.update(README, "2026/12/17", "XGBoost 3.3-0 (AL2023)", "", "x")
    assert table_rows(out)[0][1] == "XGBoost 3.3-0 (AL2023)"


def test_real_readme_is_parsed_and_rewritten_stably():
    text = (REPO / "README.md").read_text()
    newest = table_rows(text)[0][0]
    label = readme_highlights.release_name(table_rows(text)[0][1])
    out = readme_highlights.update(text, newest, label, "", "")
    assert table_rows(out) == [
        r
        for r in table_rows(text)
        if readme_highlights.parse_date(r[0])
        >= readme_highlights.one_month_before(readme_highlights.parse_date(newest))
    ]


def test_missing_section_fails():
    with pytest.raises(SystemExit):
        readme_highlights.update("# No table\n", "2026/12/17", "x", "", "")


@pytest.mark.parametrize(
    "day, expected",
    [
        (date(2026, 12, 17), date(2026, 11, 17)),
        (date(2026, 1, 5), date(2025, 12, 5)),
        (date(2026, 3, 31), date(2026, 2, 28)),
    ],
)
def test_one_month_before(day, expected):
    assert readme_highlights.one_month_before(day) == expected


@pytest.mark.parametrize(
    "python, cuda, expected",
    [
        ("py314", "cu132", "Python 3.14, CUDA 13.2."),
        ("py312", "cu129", "Python 3.12, CUDA 12.9."),
        ("py312", "", "Python 3.12."),
        ("", "", ""),
    ],
)
def test_default_highlights(python, cuda, expected):
    assert readme_highlights.default_highlights(python, cuda) == expected


def test_cli_rewrites_file(tmp_path):
    readme = tmp_path / "README.md"
    readme.write_text(README)
    subprocess.run(
        [
            "python3",
            str(SCRIPT),
            "--readme",
            str(readme),
            "--date",
            "2026/12/17",
            "--release",
            "SGLang 1.1.0 (Ubuntu)",
            "--repository",
            "sglang",
            "--public-registry",
            "true",
            "--python",
            "py312",
            "--cuda",
            "null",
        ],
        check=True,
    )
    assert table_rows(readme.read_text())[0] == [
        "2026/12/17",
        f"[SGLang 1.1.0 (Ubuntu)]({GALLERY}/sglang)",
        "Python 3.12.",
    ]


def sourced(call: str) -> str:
    result = subprocess.run(
        ["bash", "-c", f'source "{DOCS_PR}" && {call}'], check=True, capture_output=True, text=True
    )
    return result.stdout.strip()


def test_branch_and_title_are_per_os():
    assert (
        sourced("generate_branch_name vllm 0.36.0 ubuntu24.04")
        == "docs/auto-update-vllm-0.36.0-ubuntu24.04"
    )
    assert (
        sourced("generate_branch_name vllm 0.36.0 amzn2023")
        == "docs/auto-update-vllm-0.36.0-amzn2023"
    )
    assert (
        sourced("generate_pr_title vllm 0.36.0 ubuntu24.04") == "[Docs Update] vLLM 0.36.0 (Ubuntu)"
    )


@pytest.mark.parametrize(
    "framework, os_version, expected",
    [
        ("vllm", "ubuntu24.04", "vLLM 0.36.0 (Ubuntu)"),
        ("sglang", "ubuntu22.04", "SGLang 0.36.0 (Ubuntu)"),
        ("vllm", "amzn2023", "vLLM 0.36.0 (AL2023)"),
    ],
)
def test_release_label(framework, os_version, expected):
    assert sourced(f"generate_release_label {framework} 0.36.0 {os_version}") == expected
