import argparse
from pathlib import Path

from support.retrieval import POLICY, Retriever


def main():
    parser = argparse.ArgumentParser(description="Build or refresh the local policy index.")
    parser.add_argument("paths", nargs="*", type=Path)
    parser.add_argument("--semantic", action="store_true")
    args = parser.parse_args()
    retriever = Retriever(args.paths or [POLICY], semantic=args.semantic)
    print(f"Indexed {len(retriever.docs)} chunks")


if __name__ == "__main__":
    main()

