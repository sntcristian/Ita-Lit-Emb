#!/usr/bin/env python3
"""
genre_structure.py

Genre structure measures for literary genres (Biblioteca Italiana chunks).

Each CSV is one period. For every period the script:
  1. embeds each fragment with an Arctic sentence encoder (embeddings are cached);
  2. builds random intra-genre and inter-genre pairs of chunks by different authors;
  3. computes, for each genre:
       - the delta between the mean cosine similarity of its intra-genre pairs
         and the mean cosine similarity of its inter-genre pairs
       - distant relatives R
       - dispersion
       - openness and the exchange table between genres
  4. writes everything to <output_dir>/report.txt, plus a tidy results.csv.

Usage
    python genre_structure.py --input-dir data --output-dir results
    python genre_structure.py --input-dir data --output-dir results \
        --files chunks_300_400.csv chunks_500_600.csv chunks_700_800.csv

Expected columns: filename, text, author, genre (title, century, languages optional).
Fragments with a missing author are assigned to a single author, UNKNOWN_AUTHOR.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

DEFAULT_MODEL = "Snowflake/snowflake-arctic-embed-l-v2.0"
UNKNOWN_AUTHOR = "__unknown__"
SEED = 42


# --------------------------------------------------------------------------- #
# Data loading and embedding
# --------------------------------------------------------------------------- #

def load_period(path: Path, keep_languages: list[str] | None) -> pd.DataFrame:
    df = pd.read_csv(path)
    missing = {"filename", "text", "author", "genre"} - set(df.columns)
    if missing:
        sys.exit(f"{path.name}: missing columns {sorted(missing)}")

    df = df.dropna(subset=["text", "genre"]).copy()
    df["text"] = df["text"].astype(str)
    df["genre"] = df["genre"].astype(str).str.strip()

    if keep_languages and "languages" in df.columns:
        keep = {l.strip().lower() for l in keep_languages}
        tokens = df["languages"].fillna("").astype(str).str.lower().str.split(r"[,;|\s]+")
        df = df[tokens.apply(lambda ts: bool(ts) and set(t for t in ts if t) <= keep)]

    authors = df["author"].fillna(UNKNOWN_AUTHOR).astype(str).str.strip()
    df["is_anonymous"] = (authors == UNKNOWN_AUTHOR).to_numpy()
    df["author_key"] = authors
    df = df.reset_index(drop=True)

    # Unique chunk id used by the pair builders: filename::chunk_id when unique,
    # otherwise the row position.
    if "chunk_id" in df.columns:
        uid = df["filename"].astype(str) + "::" + df["chunk_id"].astype(str)
        if uid.is_unique:
            df["uid"] = uid
            return df
        print(f"  warning: filename::chunk_id is not unique in {path.name}, using row position as uid")
    df["uid"] = [f"row{i}" for i in range(len(df))]
    return df


# --------------------------------------------------------------------------- #
# Ancillary functions to build pairs
# --------------------------------------------------------------------------- #

def get_chunks_by_genre(df: pd.DataFrame) -> dict:
    """Restituisce un dizionario {genere: lista di (uid, autore)}."""
    # Gli autori mancanti (NaN) diventano un'etichetta unica, così possiamo
    # confrontarli come stringhe. Due chunk "__unknown__" risulteranno dello
    # stesso autore e quindi non verranno mai accoppiati.
    authors = df["author"].fillna(UNKNOWN_AUTHOR).astype(str).str.strip()

    chunks_by_genre = {}
    # Scorriamo il DataFrame riga per riga, prendendo uid, genere e autore.
    for uid, genre, author in zip(df["uid"], df["genre"], authors):
        # Se il genere non è ancora nel dizionario, creiamo una lista vuota.
        if genre not in chunks_by_genre:
            chunks_by_genre[genre] = []
        # Aggiungiamo il chunk alla lista del suo genere.
        chunks_by_genre[genre].append((uid, author))
    return chunks_by_genre


def pair_key(uid_a, uid_b) -> tuple:
    """Chiave che identifica una coppia indipendentemente dall'ordine."""
    # Ordinando i due uid, (A, B) e (B, A) producono la stessa chiave.
    return tuple(sorted([uid_a, uid_b]))


def pick_partners(anchor_uid, anchor_author, candidates, how_many, rng, seen_pairs):
    """Sceglie a caso fino a `how_many` partner per il chunk ancora.

    `candidates` è una lista di (uid, autore) tra cui scegliere.
    `seen_pairs` è l'insieme delle coppie già create, che viene aggiornato.
    """
    # 1. Teniamo solo i candidati di un autore diverso dall'ancora
    #    (questo esclude anche l'ancora stessa).
    valid = [(uid, author) for uid, author in candidates
             if author != anchor_author]

    # 2. Mescoliamo i candidati validi, così l'ordine in cui li proviamo è casuale.
    rng.shuffle(valid)

    # 3. Prendiamo i primi candidati che non formano una coppia già esistente,
    #    finché non ne abbiamo abbastanza.
    partners = []
    for uid, _ in valid:
        key = pair_key(anchor_uid, uid)
        if key in seen_pairs:
            continue                    # coppia già usata: passiamo al prossimo
        seen_pairs.add(key)             # registriamo la nuova coppia
        partners.append(uid)
        if len(partners) == how_many:
            break                       # abbiamo tutti i partner richiesti
    return partners


def build_intra_pairs(df: pd.DataFrame, pairs_per_chunk: int = 3,
                      seed: int = SEED) -> pd.DataFrame:
    # Generatore casuale con seed fisso, per avere risultati riproducibili.
    rng = random.Random(seed)

    # Raggruppiamo i chunk per genere: {genere: [(uid, autore), ...]}.
    chunks_by_genre = get_chunks_by_genre(df)

    pairs = []          # qui raccogliamo le coppie (chunk_a, chunk_b, genere)
    seen_pairs = set()  # coppie già create, per evitare duplicati
    incomplete = 0      # quanti chunk non hanno trovato abbastanza partner

    # Per ogni genere...
    for genre, chunks in chunks_by_genre.items():
        # ...ogni chunk del genere fa da ancora...
        for anchor_uid, anchor_author in chunks:
            # ...e cerca i suoi partner tra i chunk dello stesso genere.
            partners = pick_partners(anchor_uid, anchor_author,
                                     candidates=chunks,
                                     how_many=pairs_per_chunk,
                                     rng=rng, seen_pairs=seen_pairs)

            # Se non ne ha trovati abbastanza, lo contiamo per l'avviso finale.
            if len(partners) < pairs_per_chunk:
                incomplete += 1

            # Salviamo una coppia per ogni partner trovato.
            for partner_uid in partners:
                pairs.append((anchor_uid, partner_uid, genre))

    if incomplete:
        print(f"Warning: {incomplete} chunks got fewer than "
              f"{pairs_per_chunk} intra pairs.")

    return pd.DataFrame(pairs, columns=["chunk_a", "chunk_b", "genre"])


def build_inter_pairs(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    # Generatore casuale con seed fisso, per avere risultati riproducibili.
    rng = random.Random(seed)

    # Raggruppiamo i chunk per genere: {genere: [(uid, autore), ...]}.
    chunks_by_genre = get_chunks_by_genre(df)

    pairs = []          # qui raccogliamo le coppie (chunk_a, chunk_b, genere_a, genere_b)
    seen_pairs = set()  # coppie già create, per evitare duplicati
    missing = 0         # quante combinazioni (chunk, altro genere) sono rimaste senza coppia

    # Per ogni genere dell'ancora...
    for genre_a, chunks_a in chunks_by_genre.items():
        # ...ogni chunk del genere fa da ancora...
        for anchor_uid, anchor_author in chunks_a:
            # ...e per ciascuno degli ALTRI generi...
            for genre_b, chunks_b in chunks_by_genre.items():
                if genre_b == genre_a:
                    continue            # saltiamo il genere dell'ancora

                # ...cerchiamo UN partner in quel genere.
                partners = pick_partners(anchor_uid, anchor_author,
                                         candidates=chunks_b,
                                         how_many=1,
                                         rng=rng, seen_pairs=seen_pairs)

                if partners:
                    pairs.append((anchor_uid, partners[0], genre_a, genre_b))
                else:
                    missing += 1

    if missing:
        print(f"Warning: {missing} (chunk, genre) combinations got no inter pair.")

    return pd.DataFrame(pairs, columns=["chunk_a", "chunk_b", "genre_a", "genre_b"])


class ArcticEncoder:
    """Loads the model once and caches embeddings per (model, texts)."""

    def __init__(self, model_name, batch_size, device, max_seq_length, cache_dir: Path):
        self.model_name = model_name
        self.batch_size = batch_size
        self.device = device
        self.max_seq_length = max_seq_length
        self.cache_dir = cache_dir
        self._model = None

    def __call__(self, texts: list[str]) -> np.ndarray:
        h = hashlib.sha1(self.model_name.encode("utf-8"))
        h.update(str(self.max_seq_length).encode("utf-8"))
        for t in texts:
            h.update(b"\x00")
            h.update(t.encode("utf-8"))
        cache = self.cache_dir / f"emb_{h.hexdigest()[:16]}.npy"
        if cache.exists():
            print(f"  using cached embeddings ({cache.name})")
            return np.load(cache)

        if self._model is None:
            from sentence_transformers import SentenceTransformer
            print(f"  loading {self.model_name}")
            self._model = SentenceTransformer(self.model_name, device=self.device)
            if self.max_seq_length:
                self._model.max_seq_length = self.max_seq_length

        X = self._model.encode(
            texts,
            batch_size=self.batch_size,
            normalize_embeddings=True,
            show_progress_bar=True,
            convert_to_numpy=True,
        ).astype(np.float32)
        np.save(cache, X)
        return X


# --------------------------------------------------------------------------- #
# Core computations (X is L2-normalised, so dot product = cosine similarity)
# --------------------------------------------------------------------------- #

def unit(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.where(n == 0, 1.0, n)


def per_genre_mean(values: np.ndarray, g: np.ndarray, G: int) -> np.ndarray:
    return np.array([values[g == k].mean() for k in range(G)], dtype=float)


def pair_similarities(X, uid_to_row, chunk_a, chunk_b) -> np.ndarray:
    """Cosine similarity of each (chunk_a, chunk_b) pair."""
    ia = np.array([uid_to_row[u] for u in chunk_a], dtype=int)
    ib = np.array([uid_to_row[u] for u in chunk_b], dtype=int)
    return np.einsum("ij,ij->i", X[ia], X[ib])


def intra_inter_delta(df, X, genres, pairs_per_chunk, seed):
    """For each genre: mean cosine similarity of its intra-genre pairs minus
    mean cosine similarity of its inter-genre pairs (pairs where the genre
    appears on either side)."""
    uid_to_row = {u: i for i, u in enumerate(df["uid"])}

    intra = build_intra_pairs(df, pairs_per_chunk=pairs_per_chunk, seed=seed)
    inter = build_inter_pairs(df, seed=seed)
    intra["sim"] = pair_similarities(X, uid_to_row, intra["chunk_a"], intra["chunk_b"])
    inter["sim"] = pair_similarities(X, uid_to_row, inter["chunk_a"], inter["chunk_b"])

    rows = []
    for name in genres:
        s_intra = intra.loc[intra["genre"] == name, "sim"]
        s_inter = inter.loc[(inter["genre_a"] == name) | (inter["genre_b"] == name), "sim"]
        rows.append({
            "intra pairs": len(s_intra),
            "inter pairs": len(s_inter),
            "mean intra sim": s_intra.mean(),
            "mean inter sim": s_inter.mean(),
            "delta": s_intra.mean() - s_inter.mean(),
        })
    tab = pd.DataFrame(rows, index=pd.Index(genres, name="genre"))
    return tab, intra, inter


def nearest_other_author(X, a, kmax, block=1024):
    """k nearest neighbours of each fragment among fragments by other authors,
    sorted by decreasing similarity."""
    N = len(X)
    nbr = np.empty((N, kmax), dtype=int)
    sim = np.empty((N, kmax), dtype=np.float32)
    for s in range(0, N, block):
        e = min(s + block, N)
        S = X[s:e] @ X.T
        S[a[s:e, None] == a[None, :]] = -np.inf
        part = np.argpartition(-S, kmax - 1, axis=1)[:, :kmax]
        ps = np.take_along_axis(S, part, axis=1)
        order = np.argsort(-ps, axis=1)
        nbr[s:e] = np.take_along_axis(part, order, axis=1)
        sim[s:e] = np.take_along_axis(ps, order, axis=1)
    return nbr, sim


def distant_relatives(X, g, a, G, block=1024):
    """R_g = share of same-genre, different-author pairs less similar than the
    median between-genre (different-author) pair of the period."""
    N = len(X)
    within = [[] for _ in range(G)]
    between = []
    for s in range(0, N, block):
        e = min(s + block, N)
        S = X[s:e] @ X[s:].T
        upper = np.arange(s, N)[None, :] > np.arange(s, e)[:, None]
        valid = upper & (a[s:e, None] != a[None, s:])
        same = g[s:e, None] == g[None, s:]
        between.append(S[valid & ~same])
        for k in range(G):
            within[k].append(S[valid & same & (g[s:e, None] == k)])
    between = np.concatenate(between)
    median_between = float(np.median(between))
    rows = []
    for k in range(G):
        w = np.concatenate(within[k])
        rows.append({
            "same-genre pairs": len(w),
            "median within sim": float(np.median(w)) if len(w) else np.nan,
            "R": float((w < median_between).mean()) if len(w) else np.nan,
        })
    return pd.DataFrame(rows), median_between, len(between)


def dispersion(X, g, G):
    """Mean cosine distance from the genre centre / mean cosine distance of all
    fragments from the period centre."""
    def mean_dist(Y):
        return float(np.mean(1.0 - Y @ unit(Y.mean(axis=0))))
    d_period = mean_dist(X)
    d_genre = np.array([mean_dist(X[g == k]) for k in range(G)])
    return d_genre, d_genre / d_period, d_period


def openness(nbr, g, a, G, k, cnt_g, cnt_ag):
    """Share of each fragment's k nearest other-author neighbours belonging to
    other genres, averaged per genre, plus the exchange table and the share
    expected if neighbours were drawn at random among other-author fragments."""
    ng = g[nbr[:, :k]]
    other = (ng != g[:, None]).mean(axis=1)
    exch = np.zeros((G, G))
    np.add.at(exch, (np.repeat(g, k), ng.ravel()), 1.0)
    exch_share = exch / exch.sum(axis=1, keepdims=True)

    cnt_a = cnt_ag.sum(axis=1)
    n_candidates = len(g) - cnt_a[a]
    same_genre_candidates = cnt_g[g] - cnt_ag[a, g]
    baseline = 1.0 - same_genre_candidates / n_candidates
    return per_genre_mean(other, g, G), per_genre_mean(baseline, g, G), exch_share


# --------------------------------------------------------------------------- #
# Period analysis
# --------------------------------------------------------------------------- #

def analyse_period(df: pd.DataFrame, X: np.ndarray, ks: list[int], pairs_per_chunk: int, seed: int) -> dict:
    genres = sorted(df["genre"].unique())
    G = len(genres)
    g = df["genre"].map({name: i for i, name in enumerate(genres)}).to_numpy()
    authors, a = np.unique(df["author_key"].to_numpy(), return_inverse=True)
    nA = len(authors)
    N = len(df)
    X = unit(np.asarray(X, dtype=np.float32))

    cnt_g = np.bincount(g, minlength=G)
    cnt_ag = np.zeros((nA, G), dtype=int)
    np.add.at(cnt_ag, (a, g), 1)
    kmax = max(ks)
    if N - cnt_ag.sum(axis=1).max() < kmax:
        raise ValueError("Not enough fragments by other authors for the requested k.")

    long_rows = []

    def add(genre, measure, value):
        long_rows.append({"genre": genre, "measure": measure, "value": value})

    # 0. Composition
    comp = pd.DataFrame(index=pd.Index(genres, name="genre"))
    comp["fragments"] = cnt_g
    comp["books"] = df.groupby("genre")["filename"].nunique().reindex(genres).to_numpy()
    comp["authors"] = (cnt_ag > 0).sum(axis=0)
    comp["anonymous books"] = (
        df[df["is_anonymous"]].groupby("genre")["filename"].nunique().reindex(genres).fillna(0).astype(int).to_numpy()
    )
    if "languages" in df.columns:
        comp["languages"] = (
            df.groupby("genre")["languages"]
            .agg(lambda s: ", ".join(f"{k} {v}" for k, v in s.fillna("?").astype(str).value_counts().items()))
            .reindex(genres)
            .to_numpy()
        )

    # 1. Intra-genre vs inter-genre similarity
    delta, intra_pairs, inter_pairs = intra_inter_delta(df, X, genres, pairs_per_chunk, seed)
    for name in genres:
        add(name, "mean intra sim", delta.loc[name, "mean intra sim"])
        add(name, "mean inter sim", delta.loc[name, "mean inter sim"])
        add(name, "delta", delta.loc[name, "delta"])

    # 2. Distant relatives
    rel, median_between, n_between = distant_relatives(X, g, a, G)
    rel.index = pd.Index(genres, name="genre")
    for name in genres:
        add(name, "R", rel.loc[name, "R"])

    # 3. Dispersion
    d_genre, disp, d_period = dispersion(X, g, G)
    dis = pd.DataFrame(
        {"mean dist to genre centre": d_genre, "dispersion": disp},
        index=pd.Index(genres, name="genre"),
    )
    for gi, name in enumerate(genres):
        add(name, "dispersion", disp[gi])

    # 4. Openness
    nbr, _ = nearest_other_author(X, a, kmax)
    open_tabs = {}
    for k in ks:
        op, base, exch = openness(nbr, g, a, G, k, cnt_g, cnt_ag)
        tab = pd.DataFrame(
            {"openness": op, "random baseline": base, "openness / baseline": op / base},
            index=pd.Index(genres, name="genre"),
        )
        ex = pd.DataFrame(exch, index=pd.Index(genres, name="fragment genre"), columns=genres)
        open_tabs[k] = (tab, ex)
        for gi, name in enumerate(genres):
            add(name, f"openness k={k}", op[gi])
            add(name, f"openness baseline k={k}", base[gi])

    return {
        "N": N,
        "n_books": df["filename"].nunique(),
        "n_authors": nA,
        "centuries": sorted(df["century"].dropna().unique().tolist()) if "century" in df.columns else [],
        "composition": comp,
        "delta": delta,
        "relatives": rel,
        "median_between": median_between,
        "n_between": n_between,
        "dispersion": dis,
        "d_period": d_period,
        "openness": open_tabs,
        "long": pd.DataFrame(long_rows),
    }


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def fmt(df: pd.DataFrame) -> str:
    return df.to_string(float_format=lambda v: f"{v:.3f}", na_rep="-")


def write_report(results: list[dict], args, ks: list[int], out_path: Path) -> pd.DataFrame:
    L = []
    w = L.append
    rule = "=" * 88

    w("GENRE STRUCTURE REPORT")
    w(f"Generated: {datetime.now():%Y-%m-%d %H:%M}")
    w(f"Encoder: {args.model}")
    w(f"k: {', '.join(map(str, ks))}   intra pairs per chunk: {args.pairs_per_chunk}   seed: {args.seed}")
    if args.keep_languages:
        w(f"Languages kept: {', '.join(args.keep_languages)}")
    w("")
    w("Same-author exclusion: pairs and neighbours are always formed by texts of different authors.")
    w(f"Missing authors are assigned to a single author, {UNKNOWN_AUTHOR}.")
    w("")
    w("Definitions")
    w("  Delta     mean cosine similarity of the genre's intra-genre pairs minus mean cosine similarity")
    w("            of its inter-genre pairs. Intra pairs: up to N random same-genre partners per chunk.")
    w("            Inter pairs: one random partner per chunk in each other genre; a genre's inter pairs")
    w("            are those where it appears on either side.")
    w("  R       same-genre pairs less similar than the median between-genre pair / all same-genre pairs")
    w("  Dispersion  mean distance from the genre centre / mean distance of all period fragments from the period centre")
    w("  Openness  share of a fragment's k nearest neighbours belonging to other genres, averaged per genre;")
    w("            random baseline = share expected if neighbours were drawn at random among other-author fragments")
    w("  Similarity = cosine; distance = 1 - cosine. Pairs and neighbours always by different authors.")

    all_long = []
    for res in results:
        w("")
        w(rule)
        w(f"PERIOD: {res['period']}   (file: {res['file']})")
        if res["centuries"]:
            w(f"Centuries in data: {', '.join(str(c) for c in res['centuries'])}")
        w(f"Fragments: {res['N']}   Books: {res['n_books']}   Authors: {res['n_authors']}")
        w(rule)

        w("\n0. Composition\n")
        w(fmt(res["composition"]))

        w("\n1. Intra-genre vs inter-genre similarity (delta = mean intra sim - mean inter sim)\n")
        w(fmt(res["delta"]))

        w("\n2. Distant relatives\n")
        w(f"Median between-genre similarity: {res['median_between']:.3f}  (over {res['n_between']} pairs)")
        w(fmt(res["relatives"]))

        w("\n3. Dispersion\n")
        w(f"Mean distance of all fragments from the period centre: {res['d_period']:.3f}")
        w(fmt(res["dispersion"]))

        w("\n4. Openness")
        for k, (tab, ex) in res["openness"].items():
            w(f"\n  k = {k}\n")
            w(fmt(tab))
            w(f"\n  Exchange table (k = {k}): rows = genre of the fragment, columns = genre of its neighbours, share of neighbours\n")
            w(fmt(ex))

        lg = res["long"].copy()
        lg.insert(0, "period", res["period"])
        all_long.append(lg)

    long_df = pd.concat(all_long, ignore_index=True)
    periods = [r["period"] for r in results]

    w("")
    w(rule)
    w("SUMMARY ACROSS PERIODS (rows = genres, columns = periods)")
    w(rule)
    summary_measures = ["mean intra sim", "mean inter sim", "delta", "R", "dispersion"] + [f"openness k={k}" for k in ks]
    for m in summary_measures:
        piv = (
            long_df[long_df["measure"] == m]
            .pivot_table(index="genre", columns="period", values="value")
            .reindex(columns=periods)
        )
        w(f"\n{m}\n")
        w(fmt(piv))

    out_path.write_text("\n".join(L) + "\n", encoding="utf-8")
    return long_df


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #

def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Genre structure measures for literary genres.")
    p.add_argument("--input-dir", type=Path, required=True, help="Folder with the period CSVs")
    p.add_argument("--output-dir", type=Path, required=True, help="Folder where report.txt is written")
    p.add_argument("--files", nargs="+", default=None,
                   help="CSV names inside --input-dir (default: all chunks_*.csv, sorted)")
    p.add_argument("--model", default=DEFAULT_MODEL, help=f"Sentence encoder (default: {DEFAULT_MODEL})")
    p.add_argument("--ks", nargs="+", type=int, default=[5], help="Neighbourhood sizes (default: 5 10)")
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--device", default=None, help="cuda, mps or cpu (default: auto)")
    p.add_argument("--max-seq-length", type=int, default=None, help="Truncation length in tokens (default: model's)")
    p.add_argument("--keep-languages", nargs="+", default=None,
                   help="Keep only fragments whose 'languages' value is within this set, e.g. --keep-languages ita")
    p.add_argument("--pairs-per-chunk", type=int, default=3, help="Intra-genre partners per chunk (default: 3)")
    p.add_argument("--seed", type=int, default=SEED)
    return p.parse_args(argv)


def run(args, encoder=None):
    files = [args.input_dir / f for f in args.files] if args.files else sorted(args.input_dir.glob("chunks_*.csv"))
    if not files:
        sys.exit(f"No CSV found in {args.input_dir}")
    for f in files:
        if not f.exists():
            sys.exit(f"File not found: {f}")

    args.output_dir.mkdir(parents=True, exist_ok=True)
    cache_dir = args.output_dir / "embedding_cache"
    cache_dir.mkdir(exist_ok=True)
    if encoder is None:
        encoder = ArcticEncoder(args.model, args.batch_size, args.device, args.max_seq_length, cache_dir)

    ks = sorted(set(args.ks))
    results = []
    for f in files:
        print(f"[{f.name}]")
        df = load_period(f, args.keep_languages)
        print(f"  {len(df)} fragments, {df['genre'].nunique()} genres, {df['author_key'].nunique()} authors")
        X = encoder(df["text"].tolist())
        res = analyse_period(df, X, ks, args.pairs_per_chunk, args.seed)
        res["period"] = f.stem
        res["file"] = f.name
        results.append(res)

    report = args.output_dir / "report.txt"
    long_df = write_report(results, args, ks, report)
    long_df.to_csv(args.output_dir / "results.csv", index=False)
    print(f"Report written to {report}")
    return results


if __name__ == "__main__":
    run(parse_args())