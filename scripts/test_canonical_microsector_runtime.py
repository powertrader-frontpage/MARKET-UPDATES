"""CI checks for the master-driven canonical classification runtime."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from canonical_microsector_runtime import load_canonical_runtime


def main():
    frame, mapping, baskets, audit = load_canonical_runtime()
    assert audit["master_rows"] == 221, audit
    assert audit["verified_rows"] == 221, audit
    assert audit["canonical_microsectors"] == 54, audit
    assert audit["primary_memberships"] == 221, audit
    assert audit["duplicate_primary_memberships"] == 0, audit
    assert len(mapping) == 221
    assert sum(len(items) for items in baskets.values()) == 221
    assert len({ticker for items in baskets.values() for ticker in items}) == 221
    print("CANONICAL F&O RUNTIME: PASS")
    for key, value in audit.items():
        print(f"{key}: {value}")
    print("The F&O master is the only runtime source of stock membership and taxonomy.")


if __name__ == "__main__":
    main()
