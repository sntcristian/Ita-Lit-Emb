#!/usr/bin/env python3
"""Build a genre-balanced corpus of Italian-language books from Bibit.

Only books whose `languages` field contains "ita" are kept (e.g. "ita" and
"ita; lat"; use --ita-only to keep monolingual Italian books only). The number
of books per genre is set to the size of the smallest genre, and books are
selected greedily to maximize author diversity first and century balance second
(as in sample_chunks_by_genre.py). Up to K random chunks are then sampled per
book, and each genre is trimmed to the same number of chunks.

Chunk trimming keeps every selected book represented: chunks are ranked at
random within each book, and the first-ranked chunk of every book is kept
before any book gets a second one, and so on.
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_GENRES = ["Poesia", "Narrativa", "Trattati", "Letteratura teatrale"]
UNKNOWN = "__unknown__"
OUT_COLS = ["filename", "chunk_id", "text", "start", "author", "title",
            "genre", "century", "languages"]


def lang_set(value) -> set[str]:
    """Parse a languages field such as 'ita; lat' into {'ita', 'lat'}."""
    if pd.isna(value):
        return set()
    return {x.strip().lower() for x in str(value).split(";") if x.strip()}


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


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--books-csv", type=Path, default="data/books.csv")
    ap.add_argument("--chunks-csv", type=Path, default="data/chunks.csv")
    ap.add_argument("--out-csv", type=Path, default="data/italian_only/chunks_by_genre.csv")
    ap.add_argument("--out-books-csv", type=Path, default="data/books_ita.csv",
                    help="Where to save the list of selected books.")
    ap.add_argument("--genres", nargs="+", default=DEFAULT_GENRES)
    ap.add_argument("--ita-only", action="store_true",
                    help="Keep only books whose sole language is Italian.")
    ap.add_argument("--chunks-per-book", type=int, default=10)
    ap.add_argument("--min-chunks-per-book", type=int, default=10,
                    help="Discard books with fewer chunks than this.")
    ap.add_argument("--no-balance-chunks", action="store_true",
                    help="Do not trim genres to the same number of chunks.")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)

    books = pd.read_csv(args.books_csv)
    chunks = pd.read_csv(args.chunks_csv)

    # Language filter.
    langs = books["languages"].map(lang_set)
    is_ita = langs.map(lambda s: s == {"ita"}) if args.ita_only \
        else langs.map(lambda s: "ita" in s)
    print(f"Books with Italian ({'only' if args.ita_only else 'among languages'}): "
          f"{is_ita.sum()} / {len(books)}")
    books = books[is_ita & books["genre"].isin(args.genres)].copy()

    # Keep only books that actually have enough chunks.
    n_chunks = chunks["filename"].value_counts()
    books["n_chunks"] = books["filename"].map(n_chunks).fillna(0).astype(int)
    missing = (books["n_chunks"] == 0).sum()
    if missing:
        print(f"Warning: {missing} books have no chunks in {args.chunks_csv}; skipped.")
    books = books[books["n_chunks"] >= max(1, args.min_chunks_per_book)]

    books["author_key"] = books["author"].fillna(UNKNOWN).str.strip()
    books["century_key"] = books["century"].fillna(UNKNOWN).astype(str)

    # Number of books per genre = size of the smallest genre.
    counts = books["genre"].value_counts().reindex(args.genres, fill_value=0)
    print("\nEligible Italian books per genre:")
    print(counts.to_string())
    n = int(counts.min())
    if n == 0:
        raise SystemExit("Error: at least one genre has no eligible books.")
    print(f"\nSampling {n} books per genre (limited by '{counts.idxmin()}').")

    selected = pd.concat(
        [select_diverse_books(books[books["genre"] == g], n, rng) for g in args.genres],
        ignore_index=True,
    )

    # Sample up to K chunks per book, with a random rank within each book.
    eligible = chunks[chunks["filename"].isin(selected["filename"])]
    sampled = eligible.sample(frac=1, random_state=rng)
    sampled["rank"] = sampled.groupby("filename").cumcount()
    sampled = sampled[sampled["rank"] < args.chunks_per_book]
    sampled = sampled.merge(
        selected[["filename", "author", "title", "genre", "century", "languages"]],
        on="filename", how="left",
    )

    # Trim every genre to the same number of chunks, round-robin across books.
    if not args.no_balance_chunks:
        target = int(sampled.groupby("genre").size().min())
        print(f"Balancing chunks: {target} chunks per genre.")
        sampled = (
            sampled.sample(frac=1, random_state=rng)  # random order within a rank
            .sort_values("rank", kind="stable")
            .groupby("genre", group_keys=False)
            .head(target)
        )

    result = sampled.sort_values(["genre", "filename", "chunk_id"])[OUT_COLS]

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(args.out_csv, index=False)
    selected.drop(columns=["author_key", "century_key"]).to_csv(
        args.out_books_csv, index=False)

    # Summary per genre.
    summary = selected.groupby("genre").agg(
        books=("filename", "size"),
        authors=("author_key", "nunique"),
        centuries=("century_key", "nunique"),
    )
    summary["chunks"] = result.groupby("genre").size()
    summary["books_in_chunks"] = result.groupby("genre")["filename"].nunique()
    print(f"\nWrote {len(result)} chunks to {args.out_csv}")
    print(f"Wrote {len(selected)} books to {args.out_books_csv}\n")
    print(summary.loc[args.genres])
    print("\nBooks per century and genre:")
    print(pd.crosstab(selected["century_key"], selected["genre"]))


if __name__ == "__main__":
    main()