#!/usr/bin/env python3
"""Scrape XML books from Biblioteca Italiana (bibit0000001..N)."""
import argparse
import logging
import random
import time
from pathlib import Path

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

BASE_URL = "http://backend.bibliotecaitaliana.it/wp-json/muruca-core/v1/xml"
UA = "Mozilla/5.0 (academic-research-scraper; +mailto:name.surname@mail.com)"


def make_session(retries: int, backoff: float) -> requests.Session:
    s = requests.Session()
    r = Retry(
        total=retries,
        backoff_factor=backoff,
        status_forcelist=(408, 429, 500, 502, 503, 504),
        allowed_methods=("GET",),
        respect_retry_after_header=True,
        raise_on_status=False,
    )
    a = HTTPAdapter(max_retries=r, pool_connections=4, pool_maxsize=4)
    s.mount("https://", a)
    s.mount("http://", a)
    s.headers.update({"User-Agent": UA, "Accept": "application/xml,text/xml,*/*"})
    return s


def book_id(n: int, pad: int) -> str:
    return f"bibit{n:0{pad}d}"


def fetch_one(session, n, pad, out_dir, timeout):
    bid = book_id(n, pad)
    fpath = out_dir / f"{bid}.xml"
    if fpath.exists() and fpath.stat().st_size > 0:
        return "skip", bid
    url = f"{BASE_URL}/{bid}"
    try:
        r = session.get(url, timeout=timeout, stream=True)
    except requests.RequestException as e:
        logging.error("%s request_failed %s", bid, e)
        return "error", bid

    if r.status_code == 404:
        logging.warning("%s not_found", bid)
        return "missing", bid
    if r.status_code != 200:
        logging.error("%s http_%s", bid, r.status_code)
        return "error", bid

    tmp = fpath.with_suffix(".xml.part")
    try:
        with tmp.open("wb") as f:
            for chunk in r.iter_content(chunk_size=64 * 1024):
                if chunk:
                    f.write(chunk)
    except requests.RequestException as e:
        tmp.unlink(missing_ok=True)
        logging.error("%s stream_failed %s", bid, e)
        return "error", bid

    if tmp.stat().st_size == 0:
        tmp.unlink(missing_ok=True)
        logging.error("%s empty_response", bid)
        return "error", bid

    tmp.rename(fpath)
    logging.info("%s ok %d bytes", bid, fpath.stat().st_size)
    return "ok", bid


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--start", type=int, default=1)
    ap.add_argument("--end", type=int, default=1710)
    ap.add_argument("--pad", type=int, default=6,
                    help="Zero-padding width of the numeric id (default 7).")
    ap.add_argument("--timeout", type=float, default=30.0)
    ap.add_argument("--retries", type=int, default=5)
    ap.add_argument("--backoff", type=float, default=1.5,
                    help="Retry backoff factor (urllib3 Retry).")
    ap.add_argument("--min-delay", type=float, default=0.7)
    ap.add_argument("--max-delay", type=float, default=1.8)
    ap.add_argument("--cooldown-every", type=int, default=100,
                    help="Insert a longer pause every N requests.")
    ap.add_argument("--cooldown-seconds", type=float, default=15.0)
    ap.add_argument("--log-file", type=Path, default=None)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.log_file or (args.out_dir / "scrape.log")
    logging.basicConfig(
        filename=log_file,
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )
    random.seed(args.seed)

    session = make_session(args.retries, args.backoff)
    counts = {"ok": 0, "skip": 0, "missing": 0, "error": 0}
    requested = 0

    for n in range(args.start, args.end + 1):
        status, bid = fetch_one(session, n, args.pad, args.out_dir, args.timeout)
        counts[status] += 1
        print(f"[{n}/{args.end}] {bid}: {status}", flush=True)

        if status == "skip":
            continue
        requested += 1
        if args.cooldown_every and requested % args.cooldown_every == 0:
            time.sleep(args.cooldown_seconds)
        else:
            time.sleep(random.uniform(args.min_delay, args.max_delay))

    logging.info("summary %s", counts)
    print("Summary:", counts)


if __name__ == "__main__":
    main()
