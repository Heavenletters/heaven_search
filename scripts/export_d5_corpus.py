"""Export the published English Heavenletters from the Drupal 5 database.

Writes ingest batches (JSON arrays of 100) plus a manifest. This replaces the
old heaven_next exporter for the public corpus: the d5 site is the source of
truth for letter text, and it has moved on since the 6,620-letter corpus was
first ingested (inline links, emphasis markup, title and text fixes).

Usage:
    D5_DB_URL=mysql://user:pass@host:3306/heaven python3 scripts/export_d5_corpus.py \
        --out data/corpus/d5-20261214

Output:
    <out>/batch-NNNN-<first_nid>-<last_nid>.json   ingest batches, sorted by
                                                   publish number
    <out>/manifest.json                            counts, checksums, warnings,
                                                   and (with --compare) the diff
                                                   against an older docs.db

What is read (schema verified against the running d5 database 2026-12-14):
    node                  n.type='heavenletters', n.status=1, n.vid = current revision
    node_revisions        title, body
    localizernode         ln.language='eng'   (NOT `locale`; that is the older schema)
    content_type_heavenletters   field_heavenletter__value = publish number
    content_field_published_date field_published_date_value
    url_alias             src='node/<nid>' -> dst (the public permalink)

Cleaning:
    * The body is plain text with a few inline HTML fragments (links, em, strong,
      span, cite, blockquote). Tags are stripped to their text so the searchable
      content is the words a reader sees; `<a href>` targets are kept in
      metadata.links so the cross-references the site added are not lost.
    * CRLF becomes LF, runs of blank lines collapse to one, trailing space goes.
    * A body containing a raw `<?php` is reported as a warning, not hidden.

Nothing here writes to the database. The dump is read-only.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import json
import os
import re
import sys
import time
from pathlib import Path

BATCH_SIZE = 100

SQL = """
SELECT n.nid, n.vid, n.created, n.changed,
       nr.title, nr.body,
       COALESCE(cth.field_heavenletter__value, 0),
       COALESCE(cpd.field_published_date_value, ''),
       COALESCE((SELECT ua.dst FROM url_alias ua WHERE ua.src = CONCAT('node/', n.nid) LIMIT 1), '')
FROM node n
JOIN node_revisions nr ON nr.vid = n.vid
JOIN localizernode ln ON ln.nid = n.nid AND ln.language = 'eng'
LEFT JOIN content_type_heavenletters cth ON cth.vid = n.vid
LEFT JOIN content_field_published_date cpd ON cpd.vid = n.vid
WHERE n.type = 'heavenletters' AND n.status = 1
ORDER BY COALESCE(cth.field_heavenletter__value, 0), n.nid
"""

LINK = re.compile(r"""(?is)<a\s+([^>]*)>(.*?)</a>""")
HREF = re.compile(r"""(?i)href\s*=\s*["']([^"']*)["']""")
TITLE = re.compile(r"""(?i)title\s*=\s*["']([^"']*)["']""")
PHP = re.compile(r"(?is)<\?php.*?\?>")
SCRIPT_STYLE = re.compile(r"(?is)<(script|style)\b.*?</\1>")
ANY_TAG = re.compile(r"(?s)<[^>]+>")
BREAK = re.compile(r"(?i)<!--\s*break\s*-->")
BLANK_RUN = re.compile(r"\n{3,}")
SPACE_TAIL = re.compile(r"[ \t]+\n")


def clean_body(raw: str) -> tuple[str, list[str]]:
    """Return (plain text, list of links) from a d5 body."""
    links: list[str] = []
    text = raw

    def grab(m: re.Match) -> str:
        attrs, inner = m.group(1), m.group(2)
        href = HREF.search(attrs)
        title = TITLE.search(attrs)
        if href:
            links.append(
                json.dumps({"href": html.unescape(href.group(1)),
                            "title": html.unescape(title.group(1)) if title else ""},
                           ensure_ascii=False))
        return ANY_TAG.sub("", inner)

    text = SCRIPT_STYLE.sub(" ", text)
    text = LINK.sub(grab, text)
    text = BREAK.sub("\n", text)
    text = re.sub(r"(?i)<br\s*/?>", "\n", text)
    text = re.sub(r"(?i)</(p|div|li|h[1-6]|blockquote|tr|cite)>", "\n\n", text)
    text = ANY_TAG.sub("", text)
    text = html.unescape(text)
    text = text.replace("\r\n", "\n").replace("\r", "\n")
    text = SPACE_TAIL.sub("\n", text)
    text = "\n".join(line.strip() for line in text.split("\n"))
    text = BLANK_RUN.sub("\n\n", text)
    return text.strip(), links


def parse_db_url(url: str) -> dict:
    from urllib.parse import urlparse, unquote

    p = urlparse(url)
    if p.scheme not in ("mysql", "mysql+pymysql"):
        raise SystemExit(f"D5_DB_URL must be mysql://user:pass@host:port/db, got scheme {p.scheme!r}")
    return {
        "host": p.hostname or "localhost",
        "port": p.port or 3306,
        "user": unquote(p.username or ""),
        "password": unquote(p.password or ""),
        "database": (p.path or "/").lstrip("/"),
    }


def fetch(conn) -> list[dict]:
    with conn.cursor() as cur:
        cur.execute(SQL)
        rows = cur.fetchall()
    out = []
    for (nid, vid, created, changed, title, body, pubno, pubdate, alias) in rows:
        # use_unicode=False: every text field arrives as bytes, and the older
        # rows hold a stray cp1252 byte (0x85), so decode with replacement and
        # let the caller see it rather than have pymysql raise mid-export.
        title = _text(title)
        body = _text(body)
        pubdate = _text(pubdate)
        alias = _text(alias)
        text, links = clean_body(body)
        out.append({
            "source_id": str(nid),
            "nid": int(nid),
            "vid": int(vid),
            "title": title or "",
            "content": text,
            "links": links,
            "publish_number": int(pubno or 0),
            "published_date": pubdate or "",
            "permalink": alias or "",
            "created_at": int(created or 0),
            "updated_at": int(changed or 0),
            "raw_body": body,
        })
    return out


def _text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return value.decode("utf-8", "replace")
    return str(value)


def to_ingest_record(letter: dict) -> dict:
    return {
        "id": letter["source_id"],
        "title": letter["title"],
        "content": letter["content"],
        "nid": letter["nid"],
        "publish_number": letter["publish_number"],
        "published_date": letter["published_date"],
        "permalink": letter["permalink"],
        "created_at": letter["created_at"],
        "updated_at": letter["updated_at"],
        "links": letter["links"],
    }


def _norm_ws(s: str) -> str:
    """Normalise only what cannot change meaning: line endings and trailing space."""
    s = (s or "").replace("\r\n", "\n").replace("\r", "\n")
    s = re.sub(r"[ \t]+\n", "\n", s)
    s = re.sub(r"\n{3,}", "\n\n", s)
    return s.strip()


def compare_with(letters: list[dict], docs_db: Path) -> dict:
    import sqlite3

    db = sqlite3.connect(f"file:{docs_db}?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    old = {}
    for row in db.execute("SELECT external_id, title, content, metadata FROM docs"):
        try:
            meta = json.loads(row["metadata"] or "{}")
        except Exception:
            meta = {}
        # old corpora stored CRLF and trailing spaces; normalise both sides so
        # the count says how many letters really changed, not how many got a
        # whitespace tidy-up.
        old[row["external_id"]] = {"title": row["title"],
                                  "content": _norm_ws(row["content"]),
                                  "raw_len": len(row["content"] or ""),
                                  "meta": meta}
    db.close()

    new_ids = {l["source_id"] for l in letters}
    out = {
        "old_count": len(old), "new_count": len(letters),
        "only_in_new": sorted(new_ids - set(old)),
        "only_in_old": sorted(set(old) - new_ids),
        "text_identical": 0, "text_changed": 0, "title_changed": 0, "meta_changed": 0,
        "samples": [],
    }
    for l in letters:
        o = old.get(l["source_id"])
        if not o:
            continue
        if o["content"] == _norm_ws(l["content"]):
            out["text_identical"] += 1
        else:
            out["text_changed"] += 1
            if len(out["samples"]) < 5:
                new_words = set(l["content"].split())
                old_words = set((o["content"] or "").split())
                out["samples"].append({
                    "nid": l["nid"], "title": l["title"],
                    "added_words": sorted(new_words - old_words)[:15],
                    "removed_words": sorted(old_words - new_words)[:15],
                })
        if (o["title"] or "") != l["title"]:
            out["title_changed"] += 1
        m = o["meta"]
        if (str(m.get("publish_number", "")) != str(l["publish_number"]) or
                (m.get("published_date", "") != l["published_date"]) or
                (m.get("permalink", "") != l["permalink"])):
            out["meta_changed"] += 1
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, help="directory for batches + manifest")
    ap.add_argument("--db-url", default=os.environ.get("D5_DB_URL", ""),
                    help="mysql://user:pass@host:port/heaven (default: $D5_DB_URL)")
    ap.add_argument("--compare", default="", help="older docs.db to diff against")
    ap.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = ap.parse_args()

    if not args.db_url:
        print("set D5_DB_URL or pass --db-url", file=sys.stderr)
        return 2

    try:
        import pymysql
    except ImportError:
        print("pymysql is required: pip install pymysql (it is in requirements.txt)", file=sys.stderr)
        return 2

    cfg = parse_db_url(args.db_url)
    print(f"reading {cfg['host']}:{cfg['port']}/{cfg['database']} as {cfg['user']}")
    conn = pymysql.connect(charset="utf8mb4", use_unicode=False, connect_timeout=15, **cfg)
    try:
        started = time.time()
        letters = fetch(conn)
    finally:
        conn.close()
    print(f"read {len(letters)} published English letters in {time.time() - started:.1f}s")

    # warnings about the source, not hidden
    warnings = []
    for l in letters:
        if not l["content"]:
            warnings.append({"nid": l["nid"], "warning": "empty text after cleaning"})
        if "<?php" in l["raw_body"]:
            warnings.append({"nid": l["nid"], "warning": "body contains a raw <?php fragment"})
        if not l["permalink"]:
            warnings.append({"nid": l["nid"], "warning": "no url_alias permalink"})
        if not l["publish_number"]:
            warnings.append({"nid": l["nid"], "warning": "no publish number"})
    footer = [l for l in letters if "<?php" in l["raw_body"]]
    if footer:
        for l in footer:
            print(f"  ! nid {l['nid']} has a <?php fragment in its body")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    # deterministic: batches sorted by publish number, then nid (the SQL order)
    batches = [letters[i:i + args.batch_size] for i in range(0, len(letters), args.batch_size)]
    batch_files = []
    for n, batch in enumerate(batches, 1):
        name = f"batch-{n:04d}-{batch[0]['nid']}-{batch[-1]['nid']}.json"
        payload = [to_ingest_record(l) for l in batch]
        (out_dir / name).write_text(json.dumps(payload, ensure_ascii=False, indent=1), encoding="utf-8")
        batch_files.append(name)

    digest = hashlib.sha256()
    per_letter = []
    for l in letters:
        h = hashlib.sha256(l["content"].encode("utf-8")).hexdigest()
        digest.update(f"{l['source_id']} {h}\n".encode())
        per_letter.append({"nid": l["nid"], "publish_number": l["publish_number"],
                           "sha256": h, "chars": len(l["content"]),
                           "updated_at": l["updated_at"]})

    manifest = {
        "exported_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "source": {"host": cfg["host"], "port": cfg["port"], "database": cfg["database"]},
        "count": len(letters),
        "chars_total": sum(len(l["content"]) for l in letters),
        "batches": len(batch_files),
        "batch_files": batch_files,
        "corpus_sha256": digest.hexdigest(),
        "warnings": warnings,
        "letters": per_letter,
    }
    if args.compare:
        manifest["compare"] = compare_with(letters, Path(args.compare))
    (out_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")

    print(f"wrote {len(letters)} letters in {len(batch_files)} batches to {out_dir}")
    print(f"corpus sha256 {manifest['corpus_sha256'][:16]}  chars {manifest['chars_total']:,}")
    if warnings:
        print(f"warnings: {len(warnings)} (see manifest.json)")
    if args.compare:
        c = manifest["compare"]
        print(f"vs {args.compare}: old {c['old_count']} new {c['new_count']} | "
              f"text identical {c['text_identical']} changed {c['text_changed']} | "
              f"titles changed {c['title_changed']} | meta changed {c['meta_changed']} | "
              f"only_new {c['only_in_new']} only_old {c['only_in_old']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
