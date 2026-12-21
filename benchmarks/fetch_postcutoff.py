#!/usr/bin/env python3
"""Fetch post-cutoff (late-2026) Wikipedia plain-text articles for EN and NL corpus slices."""

from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

USER_AGENT = "LLMCompressorSurvey/0.1 (https://github.com/local-research; python urllib)"
TARGET_BYTES = 500_000  # ~500 KB per language


def api_get(lang: str, params: dict[str, str]) -> dict:
    params = {"format": "json", **params}
    url = f"https://{lang}.wikipedia.org/w/api.php?" + urllib.parse.urlencode(params)
    for attempt in range(5):
        req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
        try:
            with urllib.request.urlopen(req, timeout=20) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if e.code == 429 and attempt < 4:
                wait = float(e.headers.get("Retry-After", 2 * (attempt + 1)))
                print(f"  429 rate-limited, sleeping {wait:.1f}s...", flush=True)
                time.sleep(min(wait, 15.0))
                continue
            raise
    raise RuntimeError("Exceeded retry limit")


def strip_wikitext(wt: str) -> str:
    """Lightweight wikitext-to-prose cleaner."""
    # Remove HTML comments and <ref>...</ref> / <gallery>...</gallery> / <math>...</math>
    s = re.sub(r"<!--.*?-->", "", wt, flags=re.S)
    s = re.sub(r"<ref\b[^>]*>.*?</ref>", "", s, flags=re.S | re.I)
    s = re.sub(r"<ref\b[^>]*/\s*>", "", s, flags=re.I)
    s = re.sub(r"<(gallery|math|table|style|script)\b[^>]*>.*?</\1>", "", s, flags=re.S | re.I)
    # Remove tables {| ... |}
    s = re.sub(r"\{\|.*?\|\}", "", s, flags=re.S)
    # Remove nested templates {{...}} iteratively
    for _ in range(6):
        ns = re.sub(r"\{\{[^{}]*\}\}", "", s)
        if ns == s:
            break
        s = ns
    # Remove File/Image/Category links
    s = re.sub(
        r"\[\[(?:File|Image|Bestand|Afbeelding|Category|Categorie):[^\]]*\]\]",
        "",
        s,
        flags=re.I,
    )
    # Replace piped wikilinks [[target|label]] -> label, [[target]] -> target
    s = re.sub(r"\[\[[^|\]]*\|([^\]]+)\]\]", r"\1", s)
    s = re.sub(r"\[\[([^\]]+)\]\]", r"\1", s)
    # External links [http... label] -> label
    s = re.sub(r"\[https?://\S+\s+([^\]]+)\]", r"\1", s)
    s = re.sub(r"\[https?://\S+\]", "", s)
    # Remove remaining HTML tags and bold/italic quotes
    s = re.sub(r"<[^>]+>", "", s)
    s = s.replace("'''", "").replace("''", "")
    # Clean headings == Foo == -> Foo
    s = re.sub(r"^=+\s*(.*?)\s*=+$", r"\1", s, flags=re.M)
    # Drop reference/external-links/see-also tail sections
    s = re.split(
        r"\n(?:References|External links|See also|Bronnen|Externe links|Zie ook|Referenties)\s*\n",
        s,
        maxsplit=1,
        flags=re.I,
    )[0]
    # Collapse whitespace
    lines = [ln.strip() for ln in s.splitlines()]
    lines = [ln for ln in lines if ln and not ln.startswith(("|", "!", "*", "{", "}"))]
    return "\n\n".join(lines)


def fetch_new_articles(lang: str, target_bytes: int) -> tuple[bytes, int]:
    """Collect cleaned prose of newly created (late-2026) mainspace articles."""
    buf = bytearray()
    seen: set[int] = set()
    rccontinue: str | None = None
    article_count = 0

    while len(buf) < target_bytes:
        params = {
            "action": "query",
            "list": "recentchanges",
            "rctype": "new",
            "rcnamespace": "0",
            "rcshow": "!redirect|!bot",
            "rclimit": "200",
            "rcprop": "title|ids|timestamp|sizes",
        }
        if rccontinue:
            params["rccontinue"] = rccontinue

        data = api_get(lang, params)
        rc = data.get("query", {}).get("recentchanges", [])
        if not rc:
            break

        cand_ids = [
            str(item["pageid"])
            for item in rc
            if item.get("pageid") not in seen and item.get("newlen", 0) >= 3000
        ]
        for item in rc:
            if "pageid" in item:
                seen.add(item["pageid"])

        for i in range(0, len(cand_ids), 40):
            if len(buf) >= target_bytes:
                break
            batch = cand_ids[i : i + 40]
            time.sleep(0.5)
            rev_data = api_get(
                lang,
                {
                    "action": "query",
                    "prop": "revisions",
                    "rvprop": "content",
                    "rvslots": "main",
                    "pageids": "|".join(batch),
                },
            )
            pages = rev_data.get("query", {}).get("pages", {})
            for pid in batch:
                page = pages.get(pid, {})
                title = page.get("title", "")
                revs = page.get("revisions", [])
                if not revs:
                    continue
                wt = revs[0].get("slots", {}).get("main", {}).get("*", "")
                text = strip_wikitext(wt)
                if len(text) < 1200:
                    continue
                entry = f"\n\n=== {title} ===\n\n{text}\n"
                buf.extend(entry.encode("utf-8"))
                article_count += 1
                if len(buf) >= target_bytes:
                    break
            print(f"  [{lang}] {len(buf):,} / {target_bytes:,} bytes ({article_count} articles)", flush=True)

        rccontinue = data.get("continue", {}).get("rccontinue")
        if not rccontinue:
            break
        time.sleep(0.5)

    raw = bytes(buf[:target_bytes]).decode("utf-8", errors="ignore").encode("utf-8")
    return raw, article_count


def main() -> int:
    out_dir = Path(__file__).resolve().parent.parent / "corpus"
    out_dir.mkdir(parents=True, exist_ok=True)
    for lang, fname in [("en", "en_postcutoff.txt"), ("nl", "nl_postcutoff.txt")]:
        print(f"Fetching late-2026 {lang}.wikipedia.org new articles...", flush=True)
        raw, count = fetch_new_articles(lang, TARGET_BYTES)
        out_path = out_dir / fname
        out_path.write_bytes(raw)
        print(f"Wrote {out_path} ({len(raw):,} bytes from {count} articles)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
