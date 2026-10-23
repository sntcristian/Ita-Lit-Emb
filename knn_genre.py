"""
kNN genre classification of Italian book chunks, evaluated at chunk and book level
with Monte Carlo cross-validation.

Expected CSV columns: filename, chunk_id, text, genre (one book = one filename).

Encoders:
    st      sentence-transformer used as shipped (its own pooling)
    bert    masked LM checkpoint, mean-pooled token embeddings (local files only)
    causal  causal LM, hidden state of the last token
    tfidf   sparse TF-IDF over word unigrams

Examples:
    python knn_genre.py chunks.csv --k 5 --encoder st --model Qwen/Qwen3-Embedding-0.6B
    python knn_genre.py chunks.csv --k 5 --encoder bert --model /models/bert-base-italian-xxl-cased
    python knn_genre.py chunks.csv --k 5 --encoder causal --model sapienzanlp/Minerva-1B-base-v1.0
    python knn_genre.py chunks.csv --k 5 --encoder tfidf --max-features 20000
"""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from scipy import sparse
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split


# 1. Encoding ------------------------------------------------------------------
# Every encoder returns L2-normalized rows, so a dot product equals cosine similarity.

def encode_st(texts, args, device):
    """Sentence-transformer used as shipped, with its own pooling (Qwen3-Embedding: last token).
    No pooling layer is added here."""
    from sentence_transformers import SentenceTransformer
    model = SentenceTransformer(
        args.model,
        model_kwargs={"torch_dtype": torch.bfloat16},
        tokenizer_kwargs={"padding_side": "left"},
        device=device,
    )
    return encode_in_windows(texts, model, args.enc_batch_size)


def encode_bert(texts, args, device):
    """Local BERT checkpoint (no sentence-transformers head), so token embeddings are mean-pooled."""
    from sentence_transformers import SentenceTransformer, models
    word_emb = models.Transformer(
        args.model,
        max_seq_length=args.max_len,
        model_args={"torch_dtype": torch.bfloat16, "local_files_only": True},
    )
    pooling = models.Pooling(word_emb.get_word_embedding_dimension(), pooling_mode="mean")
    model = SentenceTransformer(modules=[word_emb, pooling], device=device)
    return encode_in_windows(texts, model, args.enc_batch_size)


def encode_in_windows(texts, model, batch_size):
    """Encode whole chunks if the model window is >= 1024 tokens. Otherwise split each chunk into
    sub-chunks that fit the window and average their embeddings (only bert, with a 512 window)."""
    max_len = model.max_seq_length
    print(f"max_seq_length del modello: {max_len}")
    kw = dict(batch_size=batch_size, show_progress_bar=True,
              normalize_embeddings=True, convert_to_numpy=True)
    if max_len >= 1024:
        return model.encode(texts, **kw)

    from chonkie import TokenChunker
    chunker = TokenChunker(tokenizer="gpt2", chunk_size=max_len, chunk_overlap=0)
    subs, offsets = [], [0]
    for text in texts:
        parts = [c.text for c in chunker.chunk(text)]
        subs.extend(parts)
        offsets.append(offsets[-1] + len(parts))
    sub_embs = model.encode(subs, **kw)
    emb = np.stack([sub_embs[a:b].mean(axis=0) for a, b in zip(offsets[:-1], offsets[1:])])
    return emb / np.clip(np.linalg.norm(emb, axis=1, keepdims=True), 1e-12, None)


@torch.no_grad()
def encode_causal(texts, model_id, device, batch_size, max_len):
    """Causal LM embeddings: L2-normalized hidden state of the last token (left padding)."""
    from tqdm import tqdm
    from transformers import AutoModel, AutoTokenizer
    tok = AutoTokenizer.from_pretrained(model_id, padding_side="left")
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModel.from_pretrained(model_id, torch_dtype=torch.bfloat16, device_map=device).eval()

    out = []
    for i in tqdm(range(0, len(texts), batch_size)):
        enc = tok(texts[i:i + batch_size], padding=True, truncation=True,
                  max_length=max_len, return_tensors="pt").to(model.device)
        last = model(**enc, use_cache=False).last_hidden_state[:, -1, :]
        out.append(F.normalize(last, p=2, dim=1).float().cpu().numpy())
    return np.vstack(out)


def encode_tfidf(texts, max_features):
    """Sparse TF-IDF over word unigrams (sublinear tf, L2-normalized rows)."""
    from sklearn.feature_extraction.text import TfidfVectorizer
    vectorizer = TfidfVectorizer(
        max_features=max_features,
        lowercase=True,
        strip_accents=None,
        token_pattern=r"(?u)\b\w\w+\b",
        norm="l2",
        sublinear_tf=True,
    )
    X = vectorizer.fit_transform(texts).astype(np.float32)
    print(X.shape, X.dtype, f"nnz={X.nnz}")
    return X, vectorizer.get_feature_names_out().astype(str)


def get_features(df, args, device, out):
    """Load cached features if they match the CSV rows and encoder, otherwise compute and cache them.
    Dense: embeddings.npz (ids, emb). TF-IDF: tfidf.npz (sparse matrix) + embeddings.npz (ids, vocab)."""
    ids = df["uid"].to_numpy(dtype=str)
    emb_path, tfidf_path = out / "embeddings.npz", out / "tfidf.npz"
    key = "vocab" if args.encoder == "tfidf" else "emb"

    if emb_path.exists():
        cached = np.load(emb_path)
        if key not in cached.files or not np.array_equal(cached["ids"].astype(str), ids):
            raise ValueError(f"{emb_path} does not match this CSV or encoder: "
                             "delete it or change --out-dir.")
        print(f"Loaded cached features from {out}")
        if args.encoder == "tfidf":
            return sparse.load_npz(tfidf_path).tocsr().astype(np.float32)
        return cached["emb"].astype(np.float32)

    texts = df["text"].astype(str).tolist()
    if args.encoder == "tfidf":
        X, vocab = encode_tfidf(texts, args.max_features)
        sparse.save_npz(tfidf_path, X)
        np.savez_compressed(emb_path, ids=ids, vocab=vocab)
        return X  # kept sparse: kNN only needs dot products

    if args.encoder == "st":
        emb = encode_st(texts, args, device)
    elif args.encoder == "bert":
        emb = encode_bert(texts, args, device)
    else:
        emb = encode_causal(texts, args.model, device, args.enc_batch_size, args.max_len)
    emb = emb.astype(np.float32)
    print(emb.shape, emb.dtype)
    np.savez_compressed(emb_path, ids=ids, emb=emb)
    return emb


# 2-3. Stratified split at book level ------------------------------------------

def split_books(book_genre, ratios, seed):
    """Each book goes entirely into one set; genre proportions are kept in every set."""
    train_r, test_r, val_r = ratios
    train, rest = train_test_split(book_genre.index, train_size=train_r,
                                   stratify=book_genre, random_state=seed)
    test, val = train_test_split(rest, train_size=test_r / (test_r + val_r),
                                 stratify=book_genre[rest], random_state=seed)
    return train, test, val


# 4. kNN with cosine similarity and majority voting ----------------------------

def knn_predict(X_train, y_train, X_test, k):
    similarity = X_test @ X_train.T
    if sparse.issparse(similarity):
        similarity = similarity.toarray()
    nearest = np.argsort(-similarity, axis=1)[:, :k]
    # Neighbours are ordered from closest, so a tie goes to the label met first
    return np.array([Counter(y_train[row]).most_common(1)[0][0] for row in nearest])


# 5-6. Evaluation ----------------------------------------------------------------

def evaluate(y_true, y_pred, classes):
    """Accuracy per class, micro (overall) and macro (mean of per-class) accuracy."""
    cm = confusion_matrix(y_true, y_pred, labels=classes)
    per_class = cm.diagonal() / cm.sum(axis=1)
    scores = dict(zip(classes, per_class))
    scores["micro"] = cm.diagonal().sum() / cm.sum()
    scores["macro"] = per_class.mean()
    return scores, pd.DataFrame(cm, index=classes, columns=classes)


def book_vote(book_ids, chunk_pred):
    """One label per book: the most frequent label among its chunk predictions."""
    votes = pd.DataFrame({"book": book_ids, "pred": chunk_pred})
    return votes.groupby("book")["pred"].agg(lambda p: Counter(p).most_common(1)[0][0])


def format_block(title, scores, cm):
    lines = [f"{title}"]
    lines += [f"  {name:<25}{value:.3f}" for name, value in scores.items()]
    lines.append("  Confusion matrix (rows = true, columns = predicted)")
    lines += ["  " + line for line in cm.to_string().splitlines()]
    return "\n".join(lines)


# 7-8. Monte Carlo cross-validation and report -----------------------------------

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("csv")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--encoder", choices=["st", "bert", "causal", "tfidf"], default="st")
    parser.add_argument("--model", default="Qwen/Qwen3-Embedding-0.6B",
                        help="Hugging Face id or local path (ignored by tfidf)")
    parser.add_argument("--enc-batch-size", type=int, default=16)
    parser.add_argument("--max-len", type=int, default=512, help="token window for bert and causal")
    parser.add_argument("--max-features", type=int, default=20000, help="vocabulary size for tfidf")
    parser.add_argument("--out-dir", help="feature cache and report folder "
                                          "(default: features/<encoder>_<model>)")
    parser.add_argument("--split", type=float, nargs=3, default=[0.6, 0.1, 0.3],
                        metavar=("TRAIN", "TEST", "VAL"))
    parser.add_argument("--folds", type=int, default=5)
    args = parser.parse_args()

    # One folder per encoder and model, so cached features are never mixed up
    name = f"tfidf_{args.max_features}" if args.encoder == "tfidf" \
        else f"{args.encoder}_{Path(args.model).name}"
    out = Path(args.out_dir or Path("features") / name)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.csv)
    if "uid" not in df:
        df["uid"] = df["filename"].astype(str) + "_" + df["chunk_id"].astype(str)
    X = get_features(df, args, device, out)
    y = df["genre"].to_numpy()
    books = df["filename"].to_numpy()
    book_genre = df.groupby("filename")["genre"].first()
    classes = sorted(book_genre.unique())

    report = [f"Encoder: {name} | k = {args.k} | folds = {args.folds} | "
              f"train/test/val = {args.split[0]}/{args.split[1]}/{args.split[2]}"]
    chunk_runs, book_runs = [], []

    for fold in range(args.folds):
        train_books, test_books, val_books = split_books(book_genre, args.split, seed=fold)
        train = np.isin(books, train_books)
        test = np.isin(books, test_books)

        chunk_pred = knn_predict(X[train], y[train], X[test], args.k)
        chunk_scores, chunk_cm = evaluate(y[test], chunk_pred, classes)

        book_pred = book_vote(books[test], chunk_pred)
        book_scores, book_cm = evaluate(book_genre[book_pred.index], book_pred, classes)

        chunk_runs.append(chunk_scores)
        book_runs.append(book_scores)
        report += [f"\n=== Fold {fold + 1} (seed {fold}) ===",
                   f"Books: {len(train_books)} train, {len(test_books)} test, {len(val_books)} val",
                   format_block("Chunk classification", chunk_scores, chunk_cm),
                   format_block("Book classification", book_scores, book_cm)]

    summary = pd.DataFrame({
        "chunk": pd.DataFrame(chunk_runs).agg(lambda s: f"{s.mean():.3f} ± {s.std():.3f}"),
        "book": pd.DataFrame(book_runs).agg(lambda s: f"{s.mean():.3f} ± {s.std():.3f}"),
    })
    report += [f"\n=== Summary: mean ± std over {args.folds} folds ===", summary.to_string()]

    (out / f"report_k{args.k}.txt").write_text("\n".join(report) + "\n", encoding="utf-8")
    print(summary.to_string())


if __name__ == "__main__":
    main()