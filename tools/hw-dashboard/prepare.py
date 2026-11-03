"""Install the tracked frontend and reuse plan into an existing private HW board."""
import argparse
from pathlib import Path
import shutil


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("board", type=Path, help="Existing local HW board directory")
    args = parser.parse_args()
    board = args.board.resolve()
    if not (board / "server.py").is_file() or not (board / "data/audit.json").is_file():
        parser.error("Expected an existing HW board with server.py and private data/audit.json")
    source = Path(__file__).resolve().parent
    for name in ("index.html", "app.js", "styles.css"):
        shutil.copyfile(source / name, board / name)
    shutil.copyfile(source.parents[1] / "support/ascend-direct-reuse.json", board / "data/direct-reuse.json")
    print(f"Updated frontend and direct-reuse plan in {board}")


if __name__ == "__main__":
    main()
