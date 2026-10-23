"""Genre classification of Italian book chunks: dense or sparse features + MLP.

1. Encode every chunk with one of four encoders (cached in out_dir, reused on later runs):
     st      sentence-transformer with its own pooling (e.g. Qwen3-Embedding: last token)
     bert    local BERT checkpoint + mean pooling (e.g. Bertoldo)
     causal  causal LM, last-token hidden state (e.g. Minerva)
     tfidf   TF-IDF over word unigrams (sparse, saved as tfidf.npz)
2. Monte Carlo CV: independent random splits of the BOOKS into train/val/test (60/10/30),
   stratified by genre, so the chunks of a book never end up in two partitions.
3. Train an MLP on chunk embeddings, keeping the epoch with the best validation macro accuracy.
4. Evaluate on test chunks, and on test books by majority vote over their chunks.
5. Write report.txt (mean ± std over folds + per-fold details) and confusion matrices per fold.
6. Write the test predictions of each fold k, with metadata and ground truth:
     predictions_fold{k}_chunks.jsonl  one line per test chunk (CSV columns, true/pred label, probs)
     predictions_fold{k}_books.jsonl   one line per test book (book metadata, votes, true/pred label)

Usage (one --out-dir per encoder, since the cache lives there):
    python genre_mlp.py --csv data/chunks.csv --out-dir runs/qwen3    --encoder st
    python genre_mlp.py --csv data/chunks.csv --out-dir runs/bertoldo --encoder bert
    python genre_mlp.py --csv data/chunks.csv --out-dir runs/minerva  --encoder causal
    python genre_mlp.py --csv data/chunks.csv --out-dir runs/tfidf    --encoder tfidf
"""

import argparse
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy import sparse
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import LabelEncoder
from torch.utils.data import DataLoader, TensorDataset

# encoder -> (default model, default max tokens, default encoding batch size)
DEFAULTS = {
    "st": ("Snowflake/snowflake-arctic-embed-l-v2.0", 8192, 4),
    "bert": ("dbmdz/bert-base-italian-xxl-cased", 512, 32),
    "causal": ("sapienzanlp/Minerva-7B-base-v1.0", 4096, 4),
    "tfidf": (None, None, None),
}
ITALIAN_TO_ENGLISH = {
    "Poesia": "Poetry",
    "Trattati": "Treatise",
    "Narrativa": "Fictional",
    "Letteratura teatrale": "Drama",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--csv", required=True, help="One row per chunk (filename, chunk_id, text, genre, ...)")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--label", default="genre")
    p.add_argument("--encoder", choices=list(DEFAULTS), default="st")
    p.add_argument("--model", default=None,
                   help="HF model id, or local checkpoint for bert (default depends on --encoder)")
    p.add_argument("--enc-batch-size", type=int, default=None)
    p.add_argument("--max-len", type=int, default=None,
                   help="bert: window in tokens (default 128); causal: truncation (default 2048)")
    p.add_argument("--max-features", type=int, default=5000, help="TF-IDF vocabulary size")
    p.add_argument("--hidden-dim", type=int, default=1024)
    p.add_argument("--dropout", type=float, default=0.3)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--epochs", type=int, default=50)
    p.add_argument("--batch-size", type=int, default=32)
    p.add_argument("--folds", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()
    model, max_len, enc_bs = DEFAULTS[args.encoder]
    args.model = args.model or model
    args.max_len = args.max_len or max_len
    args.enc_batch_size = args.enc_batch_size or enc_bs
    return args


# ----------------------------- 1. Encoding -----------------------------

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
        model_args={"torch_dtype": torch.bfloat16},
    )
    pooling = models.Pooling(word_emb.get_word_embedding_dimension(), pooling_mode="mean")
    model = SentenceTransformer(modules=[word_emb, pooling], device=device)
    return encode_in_windows(texts, model, args.enc_batch_size)


def encode_in_windows(texts, model, batch_size):
    """Encode whole chunks if the model window is >= 1024 tokens. Otherwise split each chunk into
    sub-chunks that fit the window and average their embeddings (only bert, with a 128 window)."""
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
            return sparse.load_npz(tfidf_path).toarray().astype(np.float32)
        return cached["emb"].astype(np.float32)

    texts = df["text"].astype(str).tolist()
    if args.encoder == "tfidf":
        X, vocab = encode_tfidf(texts, args.max_features)
        sparse.save_npz(tfidf_path, X)
        np.savez_compressed(emb_path, ids=ids, vocab=vocab)
        return X.toarray()  # the MLP takes dense input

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


# ----------------------------- 2-3. Splits -----------------------------

def book_splits(book_table, label, n_folds, seed):
    """Monte Carlo CV over books: each fold is an independent 60/10/30 split stratified by label."""
    names, labels = book_table["filename"].to_numpy(), book_table[label].to_numpy()
    outer = StratifiedShuffleSplit(n_splits=n_folds, test_size=0.30, random_state=seed)
    for i, (trval, te) in enumerate(outer.split(names, labels)):
        # validation = 10% of all books = 1/7 of the remaining 70%
        inner = StratifiedShuffleSplit(n_splits=1, test_size=1 / 7, random_state=seed + i)
        tr, va = next(inner.split(trval, labels[trval]))
        yield names[trval[tr]], names[trval[va]], names[te]


# ----------------------------- 4. MLP -----------------------------

class MLP(nn.Module):
    def __init__(self, in_dim, hidden_dim, n_classes, dropout=0.3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, hidden_dim // 2), nn.ReLU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim // 2, n_classes),
        )

    def forward(self, x):
        return self.net(x)


@torch.no_grad()
def predict_proba(model, X, device, bs=1024):
    model.eval()
    out = [torch.softmax(model(torch.from_numpy(X[i:i + bs]).to(device)), dim=1).cpu()
           for i in range(0, len(X), bs)]
    return torch.cat(out).numpy()


def train_mlp(X, y, tr, va, n_classes, args, device):
    model = MLP(X.shape[1], args.hidden_dim, n_classes, args.dropout).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    loss_fn = nn.CrossEntropyLoss()
    loader = DataLoader(TensorDataset(torch.from_numpy(X[tr]), torch.from_numpy(y[tr])),
                        batch_size=args.batch_size, shuffle=True)

    best_score, best_epoch, best_state = -1.0, 0, None
    for epoch in range(1, args.epochs + 1):
        model.train()
        for xb, yb in loader:
            opt.zero_grad()
            loss_fn(model(xb.to(device)), yb.to(device)).backward()
            opt.step()
        val_macro = scores(y[va], predict_proba(model, X[va], device).argmax(1), n_classes)["macro"]
        if val_macro > best_score:
            best_score, best_epoch = val_macro, epoch
            best_state = {k: v.detach().clone() for k, v in model.state_dict().items()}

    model.load_state_dict(best_state)
    return model, best_score, best_epoch


# ----------------------------- 5-6. Evaluation -----------------------------

def scores(y_true, y_pred, n_classes):
    """Per-class accuracy, micro (= overall accuracy) and macro (= mean of per-class accuracies)."""
    cm = confusion_matrix(y_true, y_pred, labels=range(n_classes))
    per_class = cm.diagonal() / cm.sum(axis=1).clip(min=1)
    return {"micro": cm.trace() / cm.sum(), "macro": per_class.mean(),
            "per_class": per_class, "cm": cm}


def majority_vote(proba, books, n_classes):
    """One prediction per book: the majority class over its chunks, ties broken by the highest
    mean probability. Returns book names, predicted class ids and vote counts per class."""
    names, preds, votes = np.unique(books), [], []
    for b in names:
        m = books == b
        v = np.bincount(proba[m].argmax(1), minlength=n_classes)
        tied = v == v.max()
        preds.append(np.argmax(np.where(tied, proba[m].mean(axis=0), -1)))
        votes.append(v)
    return names, np.array(preds), np.array(votes)


def evaluate(proba, y, books, n_classes):
    """Chunk-level scores, plus book-level scores by majority vote over each book's chunks."""
    chunk = scores(y, proba.argmax(1), n_classes)
    names, pred_book, _ = majority_vote(proba, books, n_classes)
    y_book = np.array([y[books == b][0] for b in names])
    return chunk, scores(y_book, pred_book, n_classes)


def prediction_records(df, te, proba, fold, args, label_names):
    """Test predictions of one fold as two tables: one row per chunk, one row per book.
    Labels are the original values of the label column (e.g. 'Poesia')."""
    n = len(label_names)
    chunks = df.iloc[te].drop(columns="uid")
    chunks.insert(0, "fold", fold)
    chunks["true_label"] = chunks[args.label]
    chunks["pred_label"] = label_names[proba.argmax(1)]
    chunks["probs"] = [{c: round(float(p), 4) for c, p in zip(label_names, row)} for row in proba]

    # book metadata = the columns that have a single value within every book (author, title, ...)
    meta_cols = [c for c in df.columns
                 if c != "uid" and df.groupby("filename")[c].nunique(dropna=False).max() <= 1]
    names, pred_book, votes = majority_vote(proba, df["filename"].to_numpy()[te], n)
    books = df[meta_cols].drop_duplicates("filename").set_index("filename").loc[names].reset_index()
    books.insert(0, "fold", fold)
    books["n_chunks"] = votes.sum(axis=1)
    books["votes"] = [{c: int(v) for c, v in zip(label_names, row)} for row in votes]
    books["true_label"] = books[args.label]
    books["pred_label"] = label_names[pred_book]
    return chunks, books


# ----------------------------- 8. Outputs -----------------------------

def save_cm(cm, classes, path, title):
    disp = ConfusionMatrixDisplay(cm, display_labels=classes)
    disp.plot(cmap="Blues", xticks_rotation=45, colorbar=False)
    disp.ax_.set_title(title)
    plt.tight_layout()
    plt.savefig(path, dpi=150)
    plt.close()


def write_report(path, folds, classes, books_per_class, args, dim):
    w = max(len(s) for s in classes + ["micro accuracy"])
    source = args.model or f"TfidfVectorizer, max_features={args.max_features}"
    lines = [
        f"Encoder: {args.encoder} ({source}) | feature dim: {dim}",
        f"Data: {args.csv} | label: {args.label}",
        "Books per class: " + ", ".join(f"{c} {n}" for c, n in zip(classes, books_per_class)),
        f"MLP: hidden={args.hidden_dim} dropout={args.dropout} lr={args.lr} "
        f"weight_decay={args.weight_decay} epochs={args.epochs} batch={args.batch_size} seed={args.seed}",
        f"Monte Carlo CV: {args.folds} random book-level splits 60/10/30, stratified by {args.label}",
        "",
    ]

    for level in ("chunk", "book"):
        res = [f[level] for f in folds]
        micro = np.array([r["micro"] for r in res])
        macro = np.array([r["macro"] for r in res])
        pc = np.array([r["per_class"] for r in res])
        lines += [f"=== {level.upper()} classification (mean ± std over {len(folds)} folds) ===",
                  f"  {'micro accuracy'.ljust(w)}  {micro.mean():.4f} ± {micro.std():.4f}",
                  f"  {'macro accuracy'.ljust(w)}  {macro.mean():.4f} ± {macro.std():.4f}"]
        lines += [f"  {c.ljust(w)}  {m:.4f} ± {s:.4f}"
                  for c, m, s in zip(classes, pc.mean(axis=0), pc.std(axis=0))]
        lines.append("")

    for i, f in enumerate(folds, 1):
        n_tr, n_va, n_te = f["n_books"]
        lines.append(f"=== Fold {i} | books train/val/test = {n_tr}/{n_va}/{n_te} | "
                     f"best val macro acc {f['best_val']:.4f} @ epoch {f['best_epoch']} ===")
        for level in ("chunk", "book"):
            r = f[level]
            per_class = ", ".join(f"{c} {a:.4f}" for c, a in zip(classes, r["per_class"]))
            cm = pd.DataFrame(r["cm"], index=classes, columns=classes).rename_axis(
                index="true", columns="pred")
            lines += [f"  [{level}] micro {r['micro']:.4f} | macro {r['macro']:.4f} | {per_class}",
                      textwrap.indent(cm.to_string(), "    "), ""]

    Path(path).write_text("\n".join(lines), encoding="utf-8")


# ----------------------------- Main -----------------------------

def main():
    args = parse_args()
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    df = pd.read_csv(args.csv)
    df["uid"] = df["filename"].astype(str) + "#" + df["chunk_id"].astype(str)
    if df.groupby("filename")[args.label].nunique().max() > 1:
        raise ValueError(f"Some books have chunks with different '{args.label}' values.")

    X = get_features(df, args, device, out)
    le = LabelEncoder()
    y = le.fit_transform(df[args.label].astype(str))
    classes = [ITALIAN_TO_ENGLISH.get(c, c) for c in le.classes_]
    books = df["filename"].to_numpy()
    book_table = df.groupby("filename", as_index=False)[args.label].first()
    books_per_class = book_table[args.label].value_counts().reindex(le.classes_).tolist()
    print(f"Features {X.shape} | classes {classes} | books per class {books_per_class}")

    folds = []
    splits = book_splits(book_table, args.label, args.folds, args.seed)
    for fold, (tr_b, va_b, te_b) in enumerate(splits, 1):
        torch.manual_seed(args.seed + fold)
        tr, va, te = (np.flatnonzero(np.isin(books, s)) for s in (tr_b, va_b, te_b))

        model, best_val, best_epoch = train_mlp(X, y, tr, va, len(classes), args, device)
        proba = predict_proba(model, X[te], device)
        chunk_res, book_res = evaluate(proba, y[te], books[te], len(classes))
        c_df, b_df = prediction_records(df, te, proba, fold, args, le.classes_)
        for level, table in (("chunks", c_df), ("books", b_df)):
            table.to_json(out / f"predictions_fold{fold}_{level}.jsonl",
                          orient="records", lines=True, force_ascii=False)

        folds.append({"n_books": (len(tr_b), len(va_b), len(te_b)), "best_val": best_val,
                      "best_epoch": best_epoch, "chunk": chunk_res, "book": book_res})
        for level, r in (("chunk", chunk_res), ("book", book_res)):
            save_cm(r["cm"], classes, out / f"cm_fold{fold}_{level}.png",
                    f"Fold {fold}, {level} level (acc={r['micro']:.3f})")
        print(f"Fold {fold}: chunk micro={chunk_res['micro']:.4f} macro={chunk_res['macro']:.4f} | "
              f"book micro={book_res['micro']:.4f} macro={book_res['macro']:.4f}")

    write_report(out / "report.txt", folds, classes, books_per_class, args, X.shape[1])
    print(f"Report and predictions written to {out}")


if __name__ == "__main__":
    main()