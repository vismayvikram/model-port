"""Build the ModelPort documentation snapshot from the reviewed source registry."""

import argparse
import csv
import hashlib
import json
import re
import tempfile
from pathlib import Path
from urllib.parse import urlsplit
from urllib.request import HTTPRedirectHandler, Request, build_opener

from bs4 import BeautifulSoup
from transformers import AutoTokenizer

ROOT = Path(__file__).resolve().parent
WORK = ROOT / "work"
REGISTRY = ROOT / "data" / "sources.csv"
TOKENIZER = "BAAI/bge-small-en-v1.5"
REVISION = "5c38ec7c405ec4b44b94cc5a9bb96e735b38267a"
MAX_BYTES = 16 * 1024 * 1024


def load_sources():
    """Preserve registry order because notebook chunk IDs depend on it."""
    with REGISTRY.open(encoding="utf-8-sig", newline="") as f:
        sources = list(csv.DictReader(f))
    if not sources:
        raise ValueError("Empty source registry")
    seen = set()
    for row in sources:
        page = row["page"]
        url = urlsplit(row["url"])
        if not page or page in seen or not url.hostname or url.scheme != "https":
            raise ValueError(f"Invalid or duplicate source: {row}")
        if row["stage"] not in {"onnx", "tensorflow", "litert", "pi", "micro"}:
            raise ValueError(f"Unknown stage for {page}")
        if not re.fullmatch("[0-9a-f]{64}", row["sha"]):
            raise ValueError(f"Invalid snapshot hash for {page}")
        seen.add(page)
    return sources


class RegistryOnly(HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise ValueError(f"Redirect to {newurl} requires registry review")


def download_page(url):
    request = Request(url, headers={"User-Agent": "ModelPort/1.0 (documentation research)",
                                    "Accept": "text/html"})
    with build_opener(RegistryOnly()).open(request, timeout=30) as response:
        if response.headers.get_content_type() != "text/html":
            raise ValueError(f"Expected HTML from {url}")
        raw = response.read(MAX_BYTES + 1)
    if len(raw) > MAX_BYTES:
        raise ValueError(f"Page exceeds {MAX_BYTES} bytes: {url}")
    return raw


def read_page(source, offline):
    """Use 00's URL cache and verify the bytes against the reviewed page hash."""
    url = source["url"]
    path = WORK / (hashlib.sha256(url.encode()).hexdigest() + ".html")
    cached = path.exists()
    if not cached and offline:
        raise FileNotFoundError(f"Missing offline page {source['page']}: {path}")
    raw = path.read_bytes() if cached else download_page(url)
    if hashlib.sha256(raw).hexdigest() != source["sha"]:
        raise ValueError(f"{source['page']} differs from the reviewed snapshot. "
                         f"Restore the original HTML at {path} or review a new snapshot.")
    if not cached:
        with tempfile.TemporaryDirectory(dir=WORK) as tmp:
            saved = Path(tmp) / path.name
            saved.write_bytes(raw)
            saved.replace(path)
    return raw


def parse_page(raw, source):
    """Extract headings, text, examples and table rows using notebook 00's rules."""
    soup = BeautifulSoup(raw, "html.parser")
    main = soup.select_one("article, [role=main], main, .main-content") or soup.body or soup
    for tag in main.select("nav, script, style, .headerlink"):
        tag.decompose()
    heading = ""
    anchor = ""
    blocks = []
    for tag in main.select("h1,h2,h3,h4,h5,h6,p,li,pre,tr"):
        if tag.find_parent(["li", "tr", "pre"]):
            continue
        text = tag.get_text(" ", strip=True)
        if tag.name.startswith("h"):
            section = tag.find_parent("section")
            anchor = tag.get("id") or (section.get("id", "") if section else "")
            heading = text
        elif tag.name == "tr":
            table = tag.find_parent("table")
            headers = [h.get_text(strip=True) for h in table.select("th")] if table else []
            cells = [c.get_text(strip=True) for c in tag.select("td")]
            if not cells:
                continue
            text = " | ".join(cells)
            if len(headers) == len(cells):
                text = " | ".join(f"{h} = {c}" for h, c in zip(headers, cells))
        elif tag.name == "pre":
            text = tag.get_text().strip()
        if text:
            blocks.append(dict(heading=heading, anchor=anchor, kind=tag.name, text=text))
    if not blocks:
        raise ValueError(f"No documentation content found for {source}; inspect its cached HTML page")
    return blocks


def make_chunks(blocks, tokenizer, limit=256):
    """Match notebook 03's section-aware windows, isolating table rows."""
    groups = {}
    for b in blocks:
        key = (b["page"], b["anchor"], b["heading"])
        if b["kind"] == "tr":
            key = (b["id"],)
        groups.setdefault(key, []).append(b)

    chunks = []
    for parts in groups.values():
        first = parts[0]
        title = first["page"] + " " + first["heading"] + " "
        body = ""
        positions = []
        for part in parts:
            start = len(body)
            body += part["text"] + "\n"
            positions.append((part, start, len(body)-1))
        # Token offsets locate window boundaries in the original character string.
        offsets = tokenizer(body, add_special_tokens=False, return_offsets_mapping=True,
                            verbose=False)["offset_mapping"]
        size = limit - len(tokenizer.encode(title)) - 8
        if size <= 10:
            raise ValueError(f"Insufficient token budget for {title}")
        # Advance by 90% of the body budget so neighboring windows overlap.
        for i in range(0, len(offsets), size - size//10):
            left = offsets[i][0]
            right = offsets[min(i+size, len(offsets))-1][1]
            # Store half-open character ranges relative to each original block.
            spans = {}
            for part, start, end in positions:
                if end > left and start < right:
                    spans[part["id"]] = [max(0,left-start), min(end,right)-start]
            text = title + body[left:right]
            tokens = len(tokenizer.encode(text))
            if tokens > limit:
                raise ValueError(f"Chunk exceeds {limit} tokens in {title}")
            chunks.append(dict(id=len(chunks), text=text, page=first["page"], stage=first["stage"],
                               sha=first["sha"], spans=spans, tokens=tokens))
            if i+size >= len(offsets):
                break
    return chunks


def build_snapshot(offline=False):
    blocks, inventory = [], []
    for source in load_sources():
        page = source["page"]
        raw = read_page(source, offline)
        parts = parse_page(raw, page)
        for i, block in enumerate(parts):
            block.update(page=page, url=source["url"], stage=source["stage"],
                         sha=source["sha"], id=f"{page}-{i}")
        blocks.extend(parts)
        texts = [b["text"] for b in parts]
        inventory.append(dict(
            **source, characters=sum(map(len, texts)),
            duplicates=len(texts) - len(set(texts)),
            tables_rows=sum(b["kind"] == "tr" for b in parts),
            missing_anchors=sum(not b["anchor"] for b in parts),
        ))
    tokenizer = AutoTokenizer.from_pretrained(
        TOKENIZER, revision=REVISION, local_files_only=offline, use_fast=True
    )
    chunks = make_chunks(blocks, tokenizer)
    return inventory, blocks, chunks


def save_snapshot(output, inventory, blocks, chunks):
    """Build all files together. Never replace a different snapshot in place."""
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        stage = Path(temp) / "snapshot"
        stage.mkdir()
        with (stage / "source_inventory.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=inventory[0])
            writer.writeheader()
            writer.writerows(inventory)
        with (stage / "blocks.json").open("w", encoding="utf8") as f:
            json.dump(blocks, f, indent=2)
        with (stage / "chunks.jsonl").open("w", encoding="utf8") as f:
            for chunk in chunks:
                f.write(json.dumps(chunk) + "\n")
        if output.exists():
            for file in stage.iterdir():
                existing = output / file.name
                if not existing.is_file() or existing.read_bytes() != file.read_bytes():
                    raise ValueError(f"Different snapshot at {output}. Use --output with a new directory.")
        else:
            stage.rename(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offline", action="store_true", help="Use cached pages and tokenizer only")
    parser.add_argument("--output", type=Path, default=WORK / "ingested",
                        help="Snapshot directory (default: work/ingested)")
    args = parser.parse_args()
    WORK.mkdir(exist_ok=True)
    try:
        inventory, blocks, chunks = build_snapshot(args.offline)
        save_snapshot(args.output, inventory, blocks, chunks)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Ingestion failed: {error}\n")
    print(f"{len(inventory)} pages, {len(blocks)} blocks, {len(chunks)} chunks")
    print(f"Snapshot: {args.output.resolve()}")


if __name__ == "__main__":
    main()
