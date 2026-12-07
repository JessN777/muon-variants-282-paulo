"""Report the dense AdamW learning-rate check (DEVIATIONS.md #16).

Reads results/ only (no training, no datasets), prints the report and writes
it to tables/adamw_lr_check.md:

    uv run python scripts/adamw_lr_check.py

The runs themselves come from the runner (the four adamw_lr_check* phases
of the dense study):

    caffeinate -i uv run python -m muonarch.runner --study dense
"""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from muonarch import analysis as an  # noqa: E402


def main(root: Path = ROOT) -> str:
    df = an.load_results(root)
    text = an.adamw_lr_check_report(df, "dense")
    out = root / "tables" / "adamw_lr_check.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(text)
    return text


if __name__ == "__main__":
    print(main())
    print(f"wrote {(ROOT / 'tables' / 'adamw_lr_check.md').relative_to(ROOT)}")
