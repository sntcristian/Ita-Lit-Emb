#!/usr/bin/env python3
"""Extract prologues and epilogues by genre from the Bibit corpus.

For each genre, select up to N books maximizing author and century diversity,
then take the first chunk (prologue) and the last chunk (epilogue) of each
selected book. Prologues and epilogues are written to two separate CSVs.

Book selection is greedy: at each step the script picks the book whose author
is least represented so far; ties are broken by the least represented century,
then at random. As a result every author gets one book before any author gets
a second one, and within each "round" the centuries are kept as balanced as
the data allow.

By default only books with at least 2 chunks are eligible, so that prologue
and epilogue are always distinct chunks.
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
    ap.add_argument("--out-prologues-csv", type=Path, default="data/synchronic/prologues.csv")
    ap.add_argument("--out-epilogues-csv", type=Path, default="data/synchronic/epilogues.csv")
    ap.add_argument("--out-books-csv", type=Path, default="data/synchronic/books_by_genre_p_e.csv",
                    help="Where to save the list of selected books.")
    ap.add_argument("--genres", nargs="+", default=DEFAULT_GENRES)
    ap.add_argument("--books-per-genre", type=int, default=100)
    ap.add_argument("--min-chunks-per-book", type=int, default=2,
                    help="Discard books with fewer chunks than this "
                         "(default 2, so that prologue != epilogue).")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    rng = np.random.default_rng(args.seed)
    pd.set_option("display.width", 200)
    pd.set_option("display.max_columns", 20)

    books = pd.read_csv(args.books_csv)
    chunks = pd.read_csv(args.chunks_csv)

    # Keep only books of the target genres that actually have enough chunks.
    n_chunks = chunks["filename"].value_counts()
    books = books[books["genre"].isin(args.genres)].copy()
    books["n_chunks"] = books["filename"].map(n_chunks).fillna(0).astype(int)
    too_short = (books["n_chunks"] < max(1, args.min_chunks_per_book)).sum()
    if too_short:
        print(f"Note: {too_short} books have <{args.min_chunks_per_book} chunks; skipped.")
    books = books[books["n_chunks"] >= max(1, args.min_chunks_per_book)]

    # Missing author/century are treated as a single "unknown" value.
    books["author_key"] = books["author"].fillna(UNKNOWN).str.strip()
    books["century_key"] = books["century"].fillna(UNKNOWN).astype(str)

    selected = []
    for genre in args.genres:
        g = books[books["genre"] == genre]
        if len(g) < args.books_per_genre:
            print(f"Warning: '{genre}' has only {len(g)} eligible books "
                  f"(requested {args.books_per_genre}); taking all.")
        selected.append(select_diverse_books(g, args.books_per_genre, rng))
    selected = pd.concat(selected, ignore_index=True)

    # First and last chunk of each selected book, ordered by chunk_id.
    eligible = (
        chunks[chunks["filename"].isin(selected["filename"])]
        .sort_values(["filename", "chunk_id"])
    )
    by_book = eligible.groupby("filename", sort=False)
    meta = selected[["filename", "author", "title", "genre", "century", "languages"]]

    def finalize(df: pd.DataFrame) -> pd.DataFrame:
        return (df.merge(meta, on="filename", how="left")
                .sort_values(["genre", "filename"])[OUT_COLS])

    prologues = finalize(by_book.head(1))
    epilogues = finalize(by_book.tail(1))

    for out, df in [(args.out_prologues_csv, prologues),
                    (args.out_epilogues_csv, epilogues)]:
        out.parent.mkdir(parents=True, exist_ok=True)
        df.to_csv(out, index=False)
    selected.drop(columns=["author_key", "century_key"]).to_csv(
        args.out_books_csv, index=False)

    # Summary per genre.
    summary = selected.groupby("genre").agg(
        books=("filename", "size"),
        authors=("author_key", "nunique"),
        centuries=("century_key", "nunique"),
    )
    words = lambda df: df.groupby("genre")["text"].apply(
        lambda s: int(s.str.split().str.len().median()))
    summary["prologue_words_median"] = words(prologues)
    summary["epilogue_words_median"] = words(epilogues)
    print(f"\nWrote {len(prologues)} prologues to {args.out_prologues_csv}")
    print(f"Wrote {len(epilogues)} epilogues to {args.out_epilogues_csv}")
    print(f"Wrote {len(selected)} books to {args.out_books_csv}\n")
    print(summary.loc[[g for g in args.genres if g in summary.index]])
    print("\nBooks per century and genre:")
    print(pd.crosstab(selected["century_key"], selected["genre"]))


if __name__ == "__main__":
    main()