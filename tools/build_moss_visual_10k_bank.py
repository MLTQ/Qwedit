#!/usr/bin/env python3
"""Build the 10,000-Concept Balanced MOSS Visual Autobrane Bank (`data/autobrane/moss_visual_10000.json`).

  - 20 balanced Visual Domains x 500 concepts = EXACTLY 10,000 real, deduplicated visual concepts.
  - Indices 0..999: all 1,000 hand-curated visual anchors from `data/autobrane/moss_visual_1000.json` (50/domain).
  - Indices 1000..9999: 9,000 real, human-curated Wikipedia Level 4 & Level 5 Vital Articles
    (optionally reusing a local Xenobrane cache via $XENOBRANE_ROOT + politely fetching the
     5 extra visual Level 5 lists: Animals, Plants, Cities, Weapons, Sports/Games), each
     formatted into a vivid MOSS visual prompt!
"""

from __future__ import annotations

import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request
from collections import defaultdict
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parent.parent
XENO_CACHE = Path(os.environ.get("XENOBRANE_ROOT", str(REPO_ROOT.parent / "Xenobrane"))) / "cache" / "analysis" / "platos_key"
VIS_1K_PATH = REPO_ROOT / "data" / "autobrane" / "moss_visual_1000.json"
OUT_PATH = REPO_ROOT / "data" / "autobrane" / "moss_visual_10000.json"
LOCAL_PAGE_CACHE = REPO_ROOT / "results" / "autobrane" / "wiki_visual_pages_cache.json"
LOCAL_EXTRACT_CACHE = REPO_ROOT / "results" / "autobrane" / "wiki_visual_extracts_cache.json"

UA = "QweditAutobrane/1.0 (https://github.com/MLTQ/Qwedit; visual representation geometry)"
TARGET_PER_DOMAIN = 500

EXTRA_PAGES = [
    "Wikipedia:Vital articles/Level 5/Biology and health sciences/Animals",
    "Wikipedia:Vital articles/Level 5/Biology and health sciences/Plants",
    "Wikipedia:Vital articles/Level 5/Geography/Cities",
    "Wikipedia:Vital articles/Level 5/Technology/Weapons",
    "Wikipedia:Vital articles/Level 5/Everyday life/Sports, games and recreation",
]

# Domain-specific visual prompt prefixes so MOSS activates concrete visual representations
DOMAIN_PROMPT_STYLE = [
    "A detailed wildlife photograph of {title}",                  # 0  Mammals & Wildlife
    "A crisp nature photograph of {title}",                       # 1  Birds, Marine & Insects
    "A detailed botanical photograph of {title}",                 # 2  Flora, Trees & Fungi
    "A sweeping landscape photograph of {title}",                 # 3  Landscapes & Geomorphology
    "A dramatic sky or astrophotography image of {title}",        # 4  Weather, Sky & Cosmos
    "An architectural photograph of {title}",                     # 5  Architecture & Landmarks
    "An atmospheric urban or interior photograph of {title}",     # 6  Interiors & Urban Spaces
    "A detailed photograph of {title}",                           # 7  Vehicles & Machinery
    "An editorial portrait or fashion photograph of {title}",     # 8  Portraits, Expressions & Fashion
    "A rich culinary food photograph of {title}",                 # 9  Food, Culinary & Botanicals
    "A crisp studio photograph of {title}",                       # 10 Everyday Objects & Craft
    "A detailed scientific or technical photograph of {title}",   # 11 Science, Medical & Instruments
    "A dramatic stage or musical photograph of {title}",          # 12 Music, Stage & Performing Arts
    "A detailed historical artifact or scene depicting {title}",  # 13 Historical Eras & Civilizations
    "A rich cinematic fantasy or mythological depiction of {title}",  # 14 Myth, Fantasy & Sci-Fi
    "A museum-quality fine art depiction of {title}",             # 15 Fine Art Movements & Painting
    "A crisp stylized graphic illustration of {title}",           # 16 Illustration, Comics & Graphic Styles
    "A macro material texture study of {title}",                  # 17 Materials, Surfaces & Textures
    "A cinematic photography and optics study of {title}",        # 18 Lighting, Optics & Cinematography
    "A crisp graphic design or typographic depiction of {title}", # 19 Typography, Signs & Graphic Layout
]

# Ordered candidate sources per Visual Domain: (page_title, section_keywords_or_None)
# First pass tries specific visual sections; later fallbacks broaden slightly so every domain hits 500 cleanly!
DOMAIN_SOURCES: dict[int, list[tuple[str, list[str] | None]]] = {
    0: [  # Mammals & Wildlife
        ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Animals",
         ["mammal", "cat", "dog", "cattle", "horse", "donkey", "goat", "pig", "sheep", "rodent",
          "primate", "carnivor", "cetacea", "whale", "dolphin", "bat", "marsupial", "ungulate",
          "deer", "bear", "canid", "felid", "bovid", "elephant", "camel", "rabbit", "breed"]),
        ("Wikipedia:Vital articles/Level 4/Biological and health sciences", ["mammal", "animal"]),
    ],
    1: [  # Birds, Marine & Insects
        ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Animals",
         ["bird", "fish", "reptil", "amphib", "insect", "arachnid", "spider", "crustacean",
          "mollusc", "arthropod", "invertebrate", "coral", "cnidaria", "echinoderm", "shark",
          "ray", "turtle", "snake", "lizard", "frog", "butterfly", "moth", "beetle", "bee",
          "ant", "fly", "dinosaur", "poultry", "chicken", "duck", "owl", "eagle", "parrot", "marine"]),
        ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Animals", None),
    ],
    2: [  # Flora, Trees & Fungi
        ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Plants", None),
        ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Biology", ["fungi", "mushroom", "algae", "botany", "plant", "ecology"]),
        ("Wikipedia:Vital articles/Level 5/Technology/Agriculture", None),
    ],
    3: [  # Landscapes & Geomorphology
        ("Wikipedia:Vital articles/Level 5/Geography/Physical", None),
        ("Wikipedia:Vital articles/Level 5/Physical sciences/Earth science", ["biome", "geology", "landform", "volcan", "glacier", "river", "ocean", "mountain", "desert", "forest", "cave"]),
    ],
    4: [  # Weather, Sky & Cosmos
        ("Wikipedia:Vital articles/Level 5/Physical sciences/Astronomy", None),
        ("Wikipedia:Vital articles/Level 5/Physical sciences/Earth science", ["meteorolog", "weather", "climate", "atmospher", "cloud", "storm", "wind", "precipitation", "cyclone"]),
    ],
    5: [  # Architecture & Landmarks
        ("Wikipedia:Vital articles/Level 5/Arts/Audiovisual arts", ["architect", "building", "structure", "monument", "bridge", "tower", "castle", "palace", "temple", "cathedral", "mosque", "museum", "venue", "landmark"]),
        ("Wikipedia:Vital articles/Level 4/Arts", ["architect", "venue"]),
        ("Wikipedia:Vital articles/Level 5/Geography/Cities", ["landmark", "europe", "asia", "america", "africa"]),
    ],
    6: [  # Interiors & Urban Spaces
        ("Wikipedia:Vital articles/Level 5/Geography/Cities", None),
        ("Wikipedia:Vital articles/Level 5/Everyday life", ["housing", "home", "furniture", "room", "interior", "building", "garden"]),
    ],
    7: [  # Vehicles & Machinery
        ("Wikipedia:Vital articles/Level 5/Technology/Transportation", None),
        ("Wikipedia:Vital articles/Level 5/Technology", ["machine", "engine", "mechanical", "space", "aviation", "ship", "rail", "vehicle", "energy", "industry", "infrastructure", "robot"]),
    ],
    8: [  # Portraits, Expressions & Fashion
        ("Wikipedia:Vital articles/Level 5/Everyday life", ["clothing", "fashion", "garment", "footwear", "headgear", "jewelry", "hair", "cosmetic", "dress", "costume", "textile", "body", "personal"]),
        ("Wikipedia:Vital articles/Level 5/Everyday life/Sports, games and recreation", ["sport", "athlet", "gymnast", "martial", "dance", "ski", "surf", "equestrian", "swimming", "cycling", "climbing"]),
        ("Wikipedia:Vital articles/Level 4/People", ["artist", "actor", "dancer", "singer", "fashion"]),
    ],
    9: [  # Food, Culinary & Botanicals
        ("Wikipedia:Vital articles/Level 5/Everyday life", ["food", "drink", "cook", "culinar", "cuisine", "beverage", "fruit", "vegetable", "meat", "cheese", "bread", "dessert", "spice", "herb", "tea", "coffee", "wine", "beer", "dish", "pastry", "grain", "nut"]),
        ("Wikipedia:Vital articles/Level 5/Technology/Agriculture", ["crop", "fruit", "livestock", "dairy", "horticulture"]),
        ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Plants", ["fruit", "vegetable", "spice", "culinary", "edible", "crop"]),
    ],
    10: [  # Everyday Objects & Craft
        ("Wikipedia:Vital articles/Level 5/Everyday life", ["household", "furniture", "tool", "craft", "toy", "game", "utensil", "container", "pottery", "ceramic", "textile", "clock", "watch", "lamp", "everyday"]),
        ("Wikipedia:Vital articles/Level 5/Everyday life", None),
        ("Wikipedia:Vital articles/Level 5/Technology", ["tool", "textile", "craft", "wood", "ceramic", "glass", "manufacturing", "timekeeping"]),
    ],
    11: [  # Science, Medical & Instruments
        ("Wikipedia:Vital articles/Level 5/Technology/Optical, navigation and astronomical", None),
        ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Health", ["medical", "surgery", "diagnostic", "equipment", "anatomy", "organ", "skeleton", "brain", "eye"]),
        ("Wikipedia:Vital articles/Level 5/Technology/Computing and communication", ["hardware", "computer", "electronic", "circuit", "semiconductor", "sensor", "radio", "telecommunic"]),
        ("Wikipedia:Vital articles/Level 5/Physical sciences/Physics", ["instrument", "measurement", "experiment", "particle", "detector", "nuclear", "quantum", "magnet"]),
        ("Wikipedia:Vital articles/Level 5/Biology and health sciences/Biology", ["cell", "microscop", "anatomy", "genetic", "molecule", "microorganism", "virus", "bacteria"]),
    ],
    12: [  # Music, Stage & Performing Arts
        ("Wikipedia:Vital articles/Level 5/Arts/Audiovisual arts", ["music", "instrument", "perform", "dance", "opera", "orchestra", "concert", "choir", "jazz", "rock", "folk"]),
        ("Wikipedia:Vital articles/Level 5/Arts/Narrative arts", ["theatre", "theater", "stage", "drama", "puppet", "circus", "opera", "musical", "comedy"]),
    ],
    13: [  # Historical Eras & Civilizations
        ("Wikipedia:Vital articles/Level 5/History", None),
        ("Wikipedia:Vital articles/Level 5/Technology/Weapons", ["sword", "armor", "armour", "shield", "helmet", "spear", "bow", "siege", "medieval", "ancient", "ship", "artillery", "firearm"]),
    ],
    14: [  # Myth, Fantasy & Sci-Fi
        ("Wikipedia:Vital articles/Level 5/Philosophy and religion", ["myth", "deit", "god", "legend", "creature", "folklore", "religion", "buddhis", "hindu", "shinto", "norse", "greek", "egypt", "sacred", "ritual", "symbol"]),
        ("Wikipedia:Vital articles/Level 5/Arts/Narrative arts", ["fiction", "fantasy", "science fiction", "myth", "folklore", "fairy", "monster", "character", "epic", "novel"]),
    ],
    15: [  # Fine Art Movements & Painting
        ("Wikipedia:Vital articles/Level 5/Arts/Audiovisual arts", ["visual art", "paint", "sculpt", "drawing", "printmaking", "art movement", "renaissance", "baroque", "impression", "modern art", "ceramic", "mosaic", "fresco", "artwork", "arts: general"]),
        ("Wikipedia:Vital articles/Level 5/Arts/Audiovisual arts", None),
    ],
    16: [  # Illustration, Comics & Graphic Styles
        ("Wikipedia:Vital articles/Level 5/Arts/Narrative arts", ["comic", "manga", "animat", "film", "cinema", "cartoon", "illustrat", "graphic", "television", "video game", "character"]),
        ("Wikipedia:Vital articles/Level 5/Everyday life/Sports, games and recreation", ["video game", "board game", "card game", "toy", "puzzle", "game", "recreation"]),
        ("Wikipedia:Vital articles/Level 5/Arts/Narrative arts", None),
    ],
    17: [  # Materials, Surfaces & Textures
        ("Wikipedia:Vital articles/Level 5/Physical sciences/Chemistry", ["element", "metal", "alloy", "material", "polymer", "crystal", "compound", "mineral", "ceramic", "glass", "pigment", "dye", "organic"]),
        ("Wikipedia:Vital articles/Level 5/Physical sciences/Earth science", ["mineral", "rock", "gem", "stone", "soil", "fossil", "sediment", "crystal", "igneous", "metamorphic"]),
        ("Wikipedia:Vital articles/Level 5/Technology", ["material", "metallurg", "chemical", "mining", "plastic", "paper", "fabric", "fiber", "wood"]),
    ],
    18: [  # Lighting, Optics & Cinematography
        ("Wikipedia:Vital articles/Level 5/Physical sciences/Physics", ["optic", "light", "color", "colour", "laser", "wave", "electromagnet", "photon", "spectroscop", "radiation", "acoust", "fluid", "plasma", "thermodynam"]),
        ("Wikipedia:Vital articles/Level 5/Arts/Audiovisual arts", ["photograph", "film", "cinema", "camera", "color", "colour", "lighting", "lens", "visual"]),
        ("Wikipedia:Vital articles/Level 5/Technology/Optical, navigation and astronomical", None),
        ("Wikipedia:Vital articles/Level 5/Physical sciences/Physics", None),
    ],
    19: [  # Typography, Signs & Graphic Layout
        ("Wikipedia:Vital articles/Level 5/Society and social sciences/Culture", ["writing", "alphabet", "script", "typograph", "calligraph", "book", "print", "symbol", "flag", "herald", "sign", "language", "media", "journalism", "newspaper", "communication", "map", "design"]),
        ("Wikipedia:Vital articles/Level 5/Technology/Computing and communication", ["print", "publish", "display", "type", "book", "paper", "media", "graphic", "interface", "software", "web", "signal"]),
        ("Wikipedia:Vital articles/Level 5/Society and social sciences/Culture", None),
    ],
}

SKIP_TITLE_PREFIXES = (
    "Wikipedia:", "File:", "Image:", "Category:", "Template:", "Portal:", "Help:",
    "Special:", "Talk:", "List of ", "Outline of ", "Index of ", "Timeline of ", "History of ",
)


def api_get_json(params: dict, retries: int = 8) -> dict:
    qs = urllib.parse.urlencode(params)
    url = f"https://en.wikipedia.org/w/api.php?{qs}"
    for att in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=30) as r:
                return json.loads(r.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            if att == retries - 1:
                raise
            ra = e.headers.get("Retry-After") if e.headers else None
            wait_s = float(ra) if (ra and ra.isdigit()) else min(25.0, 2.0 * (2 ** att))
            print(f"  [HTTP {e.code}] backing off {wait_s:.1f}s...", flush=True)
            time.sleep(wait_s)
        except Exception:
            if att == retries - 1:
                raise
            time.sleep(1.5 * (att + 1))
    return {}


def load_or_fetch_pages() -> dict[str, str]:
    pages: dict[str, str] = {}
    xeno_pages = XENO_CACHE / "wiki_vital_pages_cache.json"
    if xeno_pages.exists():
        pages.update(json.loads(xeno_pages.read_text(encoding="utf-8")))
    if LOCAL_PAGE_CACHE.exists():
        pages.update(json.loads(LOCAL_PAGE_CACHE.read_text(encoding="utf-8")))

    missing = [p for p in EXTRA_PAGES if p not in pages]
    if missing:
        print(f"Fetching {len(missing)} extra Wikipedia Level 5 visual lists...", flush=True)
        for p in missing:
            d = api_get_json({
                "action": "query",
                "titles": p,
                "prop": "revisions",
                "rvprop": "content",
                "rvslots": "main",
                "format": "json",
            })
            pg = next(iter(d.get("query", {}).get("pages", {}).values()))
            txt = pg.get("revisions", [{}])[0].get("slots", {}).get("main", {}).get("*", "")
            pages[p] = txt
            print(f"  fetched {p} ({len(txt)} chars)", flush=True)
            time.sleep(0.35)
        LOCAL_PAGE_CACHE.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_PAGE_CACHE.write_text(json.dumps(pages), encoding="utf-8")
    return pages


def parse_vital_sections(wikitext: str) -> list[tuple[str, list[str]]]:
    """Return [(section_path, [article_titles...])] preserving order and subsections."""
    sections: list[tuple[str, list[str]]] = []
    cur_h2 = "General"
    cur_h3 = ""
    cur_links: list[str] = []

    def flush():
        nonlocal cur_links
        if cur_links:
            sec = f"{cur_h2} / {cur_h3}" if cur_h3 else cur_h2
            sections.append((sec, cur_links))
            cur_links = []

    for line in wikitext.splitlines():
        m = re.match(r"^(==+)\s*([^=]+?)\s*\1\s*$", line)
        if m:
            flush()
            lvl = len(m.group(1))
            hdr = re.sub(r"\[\[[^\]|]+\|([^\]]+)\]\]", r"\1", m.group(2))
            hdr = re.sub(r"\[\[([^\]]+)\]\]", r"\1", hdr)
            hdr = re.sub(r"<[^>]+>", "", hdr).strip()
            if lvl == 2:
                cur_h2 = hdr
                cur_h3 = ""
            else:
                cur_h3 = hdr
            continue
        if any(bad in cur_h2.lower() for bad in ("see also", "notes", "summary", "quota", "navigation")):
            continue
        for lm in re.finditer(r"\[\[([^\]|#]+)(?:\|[^\]]+)?\]\]", line):
            title = lm.group(1).strip()
            if not title or any(title.startswith(pfx) for pfx in SKIP_TITLE_PREFIXES):
                continue
            if len(title) < 2 or len(title) > 72:
                continue
            cur_links.append(title)
    flush()
    return sections


def fetch_missing_extracts(titles: list[str], extracts: dict[str, str]) -> dict[str, str]:
    need = [t for t in titles if t not in extracts]
    if not need:
        return extracts
    print(f"Fetching concise 1-sentence Wikipedia leads for {len(need)} new visual concepts (batches of 20)...", flush=True)
    # MediaWiki prop=extracts supports up to 20 exlimit per request cleanly!
    t0 = time.time()
    for a in range(0, len(need), 20):
        batch = need[a : a + 20]
        d = api_get_json({
            "action": "query",
            "titles": "|".join(batch),
            "prop": "extracts",
            "exintro": 1,
            "explaintext": 1,
            "exsentences": 1,
            "exlimit": 20,
            "redirects": 1,
            "format": "json",
        })
        q = d.get("query", {})
        norm_map = {x["to"]: x["from"] for x in q.get("normalized", [])}
        redir_map = {x["to"]: x["from"] for x in q.get("redirects", [])}
        for pg in q.get("pages", {}).values():
            t = pg.get("title", "")
            ex = (pg.get("extract") or "").strip()
            ex = re.sub(r"\s+", " ", ex)[:220]
            if t and ex:
                extracts[t] = ex
                if t in redir_map:
                    extracts[redir_map[t]] = ex
                if t in norm_map:
                    extracts[norm_map[t]] = ex
        for t in batch:
            extracts.setdefault(t, "")
        if ((a // 20) + 1) % 25 == 0 or (a + 20) >= len(need):
            print(f"  leads fetched: {min(len(need), a + 20)}/{len(need)} ({time.time() - t0:.1f}s)", flush=True)
        time.sleep(0.18)
    LOCAL_EXTRACT_CACHE.parent.mkdir(parents=True, exist_ok=True)
    LOCAL_EXTRACT_CACHE.write_text(json.dumps(extracts, ensure_ascii=False), encoding="utf-8")
    return extracts


def main() -> None:
    vis_1k = json.loads(VIS_1K_PATH.read_text(encoding="utf-8"))
    anchors = vis_1k["concepts"]
    assert len(anchors) == 1000

    # Domain names & colors from moss_visual_1000.json
    dom_names = [""] * 20
    dom_colors = [""] * 20
    for c in anchors:
        dom_names[c["domain_idx"]] = c["domain"]
        dom_colors[c["domain_idx"]] = c["color"]

    pages = load_or_fetch_pages()
    parsed = {k: parse_vital_sections(v) for k, v in pages.items()}

    # Global deduplication set (normalized lowercase)
    used: set[str] = {c["name"].strip().lower() for c in anchors}
    per_dom_added: dict[int, list[tuple[str, str]]] = defaultdict(list)

    # Round-robin across subsections inside each domain so every domain is richly balanced!
    for d_idx in range(20):
        need = TARGET_PER_DOMAIN - 50
        buckets: list[tuple[str, list[str]]] = []
        for page_title, kws in DOMAIN_SOURCES[d_idx]:
            secs = parsed.get(page_title, [])
            for sec_name, links in secs:
                if kws is not None:
                    sl = sec_name.lower()
                    if not any(kw in sl for kw in kws):
                        continue
                if links:
                    buckets.append((sec_name, links))

        # Interleave across buckets so we don't starve any subtopic
        cursors = [0] * len(buckets)
        while len(per_dom_added[d_idx]) < need:
            progressed = False
            for bi, (sec_name, links) in enumerate(buckets):
                if len(per_dom_added[d_idx]) >= need:
                    break
                while cursors[bi] < len(links):
                    title = links[cursors[bi]]
                    cursors[bi] += 1
                    key = title.strip().lower()
                    if key in used:
                        continue
                    used.add(key)
                    per_dom_added[d_idx].append((title, sec_name))
                    progressed = True
                    break
            if not progressed:
                break
        print(f"  Domain {d_idx:2d} ({dom_names[d_idx]:36s}): 50 anchors + {len(per_dom_added[d_idx]):3d} wiki = {50 + len(per_dom_added[d_idx])}", flush=True)
        assert len(per_dom_added[d_idx]) == need, f"Domain {d_idx} only got {len(per_dom_added[d_idx])}/{need}!"

    # Load existing cached Wikipedia extracts and fetch only missing ones
    extracts: dict[str, str] = {}
    xeno_ext = XENO_CACHE / "wiki_vital_9k_extracts_cache.json"
    if xeno_ext.exists():
        extracts.update(json.loads(xeno_ext.read_text(encoding="utf-8")))
    if LOCAL_EXTRACT_CACHE.exists():
        extracts.update(json.loads(LOCAL_EXTRACT_CACHE.read_text(encoding="utf-8")))

    all_new_titles = [t for d_idx in range(20) for (t, _) in per_dom_added[d_idx]]
    extracts = fetch_missing_extracts(all_new_titles, extracts)

    # Assemble final 10,000 concepts (0..999 curated anchors, 1000..9999 wiki visual articles)
    concepts = list(anchors)
    next_idx = 1000
    for d_idx in range(20):
        style_tpl = DOMAIN_PROMPT_STYLE[d_idx]
        for title, sec_name in per_dom_added[d_idx]:
            lead = (extracts.get(title) or "").strip()
            if lead:
                prompt = f"{style_tpl.format(title=title)}. {lead}"
            else:
                prompt = f"{style_tpl.format(title=title)}, illustrating {sec_name}."
            concepts.append({
                "idx": next_idx,
                "name": title,
                "domain": dom_names[d_idx],
                "domain_idx": d_idx,
                "color": dom_colors[d_idx],
                "context": lead if lead else sec_name,
                "prompt": prompt,
                "source": "wiki_visual_9k",
            })
            next_idx += 1

    assert len(concepts) == 10000
    payload = {
        "name": "MOSS Visual Autobrane Bank 10K (20 Visual Domains x 500 = 10,000)",
        "n_concepts": len(concepts),
        "n_domains": 20,
        "concepts_per_domain": 500,
        "sources": ["moss_visual_1k", "wiki_visual_9k"],
        "concepts": concepts,
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"DONE -> {OUT_PATH} ({OUT_PATH.stat().st_size / (1024**2):.2f} MiB, {len(concepts)} visual concepts!)")


if __name__ == "__main__":
    main()
