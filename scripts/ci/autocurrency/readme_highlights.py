#!/usr/bin/env python3
"""Add a row to the README "Release Highlights" table, dropping the bottom row and rows older than a month.

Re-adding a release that already has a row is a no-op (the date is ignored).

Usage:
  readme_highlights.py --readme README.md --date 2026/12/11 \
      --release "vLLM 0.35.0 (Ubuntu)" --repository vllm --public-registry true \
      --python py314 --cuda cu132
"""

import argparse
import re
import sys
from datetime import date
from pathlib import Path

HEADING = "### 🚀 Release Highlights"
GALLERY = "https://gallery.ecr.aws/deep-learning-containers"
DATE_FORMAT = re.compile(r"^\d{4}/\d{2}/\d{2}$")
LINK = re.compile(r"^\[(?P<text>.+)\]\(.+\)$")


def parse_date(value: str) -> date:
    year, month, day = (int(part) for part in value.split("/"))
    return date(year, month, day)


def one_month_before(day: date) -> date:
    year, month = (day.year, day.month - 1) if day.month > 1 else (day.year - 1, 12)
    # Clamp, so Mar 31 maps to the last day of Feb.
    for candidate in range(day.day, 27, -1):
        try:
            return date(year, month, candidate)
        except ValueError:
            continue
    return date(year, month, min(day.day, 28))


def python_label(python: str) -> str:
    """py314 -> 3.14"""
    digits = python.removeprefix("py")
    return f"{digits[0]}.{digits[1:]}"


def cuda_label(cuda: str) -> str:
    """cu132 -> 13.2, cu129 -> 12.9"""
    digits = cuda.removeprefix("cu")
    return f"{digits[:-1]}.{digits[-1]}"


def default_highlights(python: str, cuda: str) -> str:
    parts = []
    if python:
        parts.append(f"Python {python_label(python)}")
    if cuda:
        parts.append(f"CUDA {cuda_label(cuda)}")
    return ", ".join(parts) + "." if parts else ""


def release_name(cell: str) -> str:
    match = LINK.match(cell)
    return match.group("text") if match else cell


def split_row(line: str) -> list[str]:
    return [cell.strip() for cell in line.strip().strip("|").split("|")]


def render(rows: list[list[str]]) -> list[str]:
    widths = [max(len(row[i]) for row in rows) for i in range(len(rows[0]))]
    header, *body = rows
    lines = ["| " + " | ".join(c.ljust(w) for c, w in zip(header, widths)) + " |"]
    lines.append("| " + " | ".join("-" * w for w in widths) + " |")
    lines += ["| " + " | ".join(c.ljust(w) for c, w in zip(row, widths)) + " |" for row in body]
    return lines


def update(text: str, release_date: str, release: str, link: str, highlights: str) -> str:
    lines = text.split("\n")
    try:
        start = lines.index(HEADING)
    except ValueError:
        raise SystemExit(f"README has no '{HEADING}' section")

    first = next(i for i in range(start + 1, len(lines)) if lines[i].startswith("|"))
    end = first
    while end < len(lines) and lines[end].startswith("|"):
        end += 1

    header, _separator, *body = (split_row(line) for line in lines[first:end])
    size = len(body)
    if any(release_name(row[1]) == release for row in body):
        print(f"Release Highlights already lists {release}; leaving the row as is.")
    else:
        cell = f"[{release}]({link})" if link else release
        body.insert(0, [release_date, cell, highlights])

    cutoff = one_month_before(parse_date(release_date))
    kept = [row for row in body if not DATE_FORMAT.match(row[0]) or parse_date(row[0]) >= cutoff]
    for row in body:
        if row not in kept:
            print(f"Dropping {release_name(row[1])} ({row[0]}): older than {cutoff:%Y/%m/%d}.")
    # Newest first; a stable sort keeps same-day rows in their current order.
    kept.sort(key=lambda row: row[0], reverse=True)
    # The table never grows: a new row pushes the bottom one out.
    for row in kept[size:]:
        print(f"Dropping {release_name(row[1])} ({row[0]}) to keep {size} rows.")
    kept = kept[:size] if size else kept

    return "\n".join(lines[:first] + render([header, *kept]) + lines[end:])


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--readme", required=True, type=Path)
    parser.add_argument("--date", required=True, help="Release date, YYYY/MM/DD")
    parser.add_argument("--release", required=True, help='Row label, e.g. "vLLM 0.35.0 (Ubuntu)"')
    parser.add_argument("--repository", required=True, help="Public ECR repository name")
    parser.add_argument("--public-registry", default="true")
    parser.add_argument("--python", default="")
    parser.add_argument("--cuda", default="")
    args = parser.parse_args()

    if not DATE_FORMAT.match(args.date):
        parser.error(f"--date must be YYYY/MM/DD, got {args.date}")

    cuda = "" if args.cuda in ("", "null") else args.cuda
    python = "" if args.python in ("", "null") else args.python
    link = f"{GALLERY}/{args.repository}" if args.public_registry == "true" else ""

    text = args.readme.read_text()
    args.readme.write_text(
        update(text, args.date, args.release, link, default_highlights(python, cuda))
    )
    return 0


if __name__ == "__main__":
    sys.exit(main())
