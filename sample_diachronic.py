#!/usr/bin/env python3
"""Build a diachronic corpus from Bibit, balanced by genre within each period.

The books are split into periods (default: 300-400, 500-600, 700-800). Within
each period, the number of books per genre is set to the size of the smallest
genre in that period, so that all genres are equally represented. Books are
selected greedily to maximize author diversity first and century balance
second (as in sample_chunks_by_genre.py). Then up to K random chunks are
sampled from each selected book.

One CSV is written per period: chunks_<start>_<end>.csv.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_GENRES = ["Poesia", "Narrativa", "Trattati", "Letteratura teatrale"]
DEFAULT_PERIODS = ["300-400", "500-600", "700-800"]
UNKNOWN = "__unknown__"
OUT_COLS = ["filename", "chunk_id", "text", "start", "author", "title",
            "genre", "century", "languages"]


def parse_period(s: str) -> tuple[int, int]:
    lo, hi = (int(x) for x in s.split("-"))
    if lo > hi:
        raise argparse.ArgumentTypeError(f"Invalid period: {s}")
    return lo, hi


def select_diverse_books(books: pd.DataFrame, n: int,
                         rng: np.random.Generator) -> pd.DataFrame:
    """Greedily pick up to n books, maximizing distinct authors, then centuries."""
    # Shuffle once so that ties in the greedy key are broken at random.
    pool = books.sample(frac=1, random_state=rng).reset_index(drop=True)
    authors = pool["author_key"].tolist()
    centuries = pool["century_key"].tolist()

    author_n, century_n = Counter(), Counter()
    remaining = list(range(len(pool)))
    chosen = []
    while remaining and len(chosen) < n:
        best = min(remaining,
                   key=lambda i: (author_n[authors[i]], century_n[centuries[i]]))
        chosen.append(best)
        remaining.remove(best)
        author_n[authors[best]] += 1
        century_n[centuries[best]] += 1
    return pool.iloc[chosen]


def sample_chunks(chunks: pd.DataFrame, selected: pd.DataFrame, k: int,
                  rng: np.random.Generator) -> pd.DataFrame:
    """Sample up to k random chunks per selected book and attach metadata."""
    eligible = chunks[chunks["filename"].isin(selected["filename"])]
    sampled = (
        eligible.sample(frac=1, random_state=rng)
        .groupby("filename", group_keys=False)
        .head(k)
    )
    return (
        sampled.merge(
            selected[["filename", "author", "title", "genre", "century", "languages"]],
            on="filename", how="left",
        )
        .sort_values(["genre", "filename", "chunk_id"])
        [OUT_COLS]
    )


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--books-csv", type=Path, default="../data/books.csv")
    ap.add_argument("--chunks-csv", type=Path, default="../data/chunks.csv")
    ap.add_argument("--out-dir", type=Path, default="../data/diachronic_mix/")
    ap.add_argument("--genres", nargs="+", default=DEFAULT_GENRES)
    ap.add_argument("--periods", nargs="+", type=parse_period,
                    default=[parse_period(p) for p in DEFAULT_PERIODS],
                    help="Century ranges, inclusive (e.g. 300-400 500-600).")
    ap.add_argument("--chunks-per-book", type=int, default=10)
    ap.add_argument("--min-chunks-per-book", type=int, default=5,
                    help="Discard books with fewer chunks than this.")
    ap.add_argument("--same-size-across-periods", action="store_true",
                    help="Use the smallest genre/period cell for all periods, "
                         "so that every period has the same number of books.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    books = pd.read_csv(args.books_csv)
    chunks = pd.read_csv(args.chunks_csv)

    # Keep only books of the target genres that actually have enough chunks.
    n_chunks = chunks["filename"].value_counts()
    books = books[books["genre"].isin(args.genres)].copy()
    books["n_chunks"] = books["filename"].map(n_chunks).fillna(0).astype(int)
    missing = (books["n_chunks"] == 0).sum()
    if missing:
        print(f"Warning: {missing} books have no chunks in {args.chunks_csv}; skipped.")
    books = books[books["n_chunks"] >= max(1, args.min_chunks_per_book)]

    books["century_num"] = pd.to_numeric(books["century"], errors="coerce")
    books["author_key"] = books["author"].fillna(UNKNOWN).str.strip()
    books["century_key"] = books["century_num"].astype("Int64").astype(str)

    # Available books per period and genre.
    period_books = {
        (lo, hi): books[books["century_num"].between(lo, hi)]
        for lo, hi in args.periods
    }
    counts = pd.DataFrame({
        f"{lo}-{hi}": b["genre"].value_counts().reindex(args.genres, fill_value=0)
        for (lo, hi), b in period_books.items()
    })
    print("Eligible books per genre and period:")
    print(counts, "\n")

    global_n = int(counts.min().min())
    all_selected = []
    for (lo, hi), pb in period_books.items():
        n = global_n if args.same_size_across_periods else int(counts[f"{lo}-{hi}"].min())
        if n == 0:
            print(f"Warning: period {lo}-{hi} has a genre with no books; skipped.")
            continue

        selected = pd.concat(
            [select_diverse_books(pb[pb["genre"] == g], n, rng) for g in args.genres],
            ignore_index=True,
        )
        result = sample_chunks(chunks, selected, args.chunks_per_book, rng)

        out = args.out_dir / f"chunks_{lo}_{hi}.csv"
        out.parent.mkdir(parents=True, exist_ok=True)
        result.to_csv(out, index=False)

        summary = selected.groupby("genre").agg(
            books=("filename", "size"),
            authors=("author_key", "nunique"),
        )
        summary["chunks"] = result.groupby("genre").size()
        print(f"=== Period {lo}-{hi}: {n} books per genre, "
              f"{len(result)} chunks -> {out}")
        print(summary.loc[args.genres])
        print(pd.crosstab(selected["genre"], selected["century_key"]), "\n")
        all_selected.append(selected.assign(period=f"{lo}-{hi}"))

    if all_selected:
        books_out = args.out_dir / "books_by_period.csv"
        (pd.concat(all_selected, ignore_index=True)
         .drop(columns=["author_key", "century_key", "century_num"])
         .to_csv(books_out, index=False))
        print(f"Selected books saved to {books_out}")


if __name__ == "__main__":
    main()