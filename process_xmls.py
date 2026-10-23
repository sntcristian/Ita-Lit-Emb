#!/usr/bin/env python3
"""Convert Bibit TEI XML files to books.csv and chunks.csv."""
import argparse
import csv
import logging
import sys
from pathlib import Path

from lxml import etree
from chonkie import RecursiveChunker

csv.field_size_limit(sys.maxsize)


def strip_ns(root):
    for el in root.iter():
        if isinstance(el.tag, str) and "}" in el.tag:
            el.tag = el.tag.split("}", 1)[1]
    return root


def text_of(node):
    if node is None:
        return ""
    return " ".join(" ".join(node.itertext()).split())


def first(root, xpath):
    nodes = root.xpath(xpath)
    return nodes[0] if nodes else None


def extract_metadata(root):
    title = text_of(first(root, ".//teiHeader//sourceDesc//bibl/title"))
    author = text_of(first(root, ".//teiHeader//sourceDesc//bibl/author"))

    langs = root.xpath(".//teiHeader//profileDesc//langUsage/language")
    languages = "; ".join((l.get("id") or text_of(l)) for l in langs)

    cgb = root.xpath(".//teiHeader//profileDesc//textClass//keywords[@scheme='CGB']/term")
    genre = "; ".join(text_of(t) for t in cgb)

    cdd = root.xpath(".//teiHeader//profileDesc//textClass//keywords[@scheme='CDD']/term")
    dewey = "; ".join(text_of(t) for t in cdd)

    century = text_of(first(root, ".//teiHeader//profileDesc//creation/date"))

    return title, author, languages, genre, dewey, century


def extract_text(root):
    node = first(root, ".//text")
    return text_of(node) if node is not None else ""


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--xml-dir", type=Path, required=True)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--chunk-size", type=int, default=1024)
    ap.add_argument("--tokenizer", default="gpt2")
    ap.add_argument("--log-file", type=Path, default=None)
    args = ap.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_file = args.log_file or (args.out_dir / "convert.log")
    logging.basicConfig(
        filename=log_file, level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
    )

    chunker = RecursiveChunker(
        tokenizer=args.tokenizer,
        chunk_size=args.chunk_size,
    )

    parser = etree.XMLParser(recover=True, huge_tree=True)
    files = sorted(args.xml_dir.glob("*.xml"))
    books_csv = args.out_dir / "books.csv"
    chunks_csv = args.out_dir / "chunks.csv"

    with books_csv.open("w", newline="", encoding="utf-8") as bf, \
         chunks_csv.open("w", newline="", encoding="utf-8") as cf:
        bw = csv.writer(bf)
        cw = csv.writer(cf)
        bw.writerow(["filename", "title", "author", "languages", "genre",
                     "dewey", "century", "num_tokens"])
        cw.writerow(["filename", "chunk_id", "text", "start"])

        for i, fp in enumerate(files, 1):
            try:
                root = strip_ns(etree.parse(str(fp), parser).getroot())
                title, author, languages, genre, dewey, century = extract_metadata(root)
                text = extract_text(root)
                if not text:
                    logging.warning("%s empty_text", fp.name)
                    continue
                chunks = chunker.chunk(text)
                num_tokens = sum(c.token_count for c in chunks)
                bw.writerow([fp.name, title, author, languages, genre,
                             dewey, century, num_tokens])
                for idx, ch in enumerate(chunks):
                    cw.writerow([fp.name, idx, ch.text, ch.start_index])
                if i % 50 == 0:
                    print(f"[{i}/{len(files)}] processed", flush=True)
            except Exception as e:
                logging.error("%s failed %s", fp.name, e)

    print(f"Done. {books_csv}, {chunks_csv}")


if __name__ == "__main__":
    main()
