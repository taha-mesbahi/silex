#!/usr/bin/env python3
"""Build the bilingual static site. Standard library only.

Figures come from the benchmark files, so the page cannot drift from them.
Repository and site addresses come from GitHub Actions or the command line.
"""

import argparse
import html
import json
import os
import re
import shutil
from pathlib import Path
from statistics import median
from urllib.parse import urlsplit

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
LANGS = {"en": "", "fr": "fr/"}
MODELS = [
    ("planets-4", "Qwen3 4B", "resident"),
    ("planets-8", "Qwen3 8B", "resident"),
    ("planets-14", "Qwen3 14B", "resident"),
    ("planets-32", "Qwen3 32B", "resident"),
    ("planets-moe", "Qwen3 30B-A3B", "resident"),
    ("planets-moe", "Qwen3 30B-A3B", "limited"),
]
ASSETS = {
    "site/site.css": "site.css",
    "site/site.js": "site.js",
    "web/space-grotesk.woff2": "space-grotesk.woff2",
    "docs/mark.svg": "mark.svg",
    "docs/social.png": "social.png",
    "docs/chat.png": "chat-en.png",
    "docs/chat-fr.png": "chat-fr.png",
    "llms.txt": "llms.txt",
} | {f"docs/{name}-{lang}.{ext}": f"{name}-{lang}.{ext}" for name in ("split", "experts") for lang in LANGS for ext in ("gif", "png")}


def web_address(text):
    parts = urlsplit(text)
    if parts.scheme != "https" or not parts.netloc or re.search(r"[\s\"'<>]", text):
        raise argparse.ArgumentTypeError(f"expected an https address: {text}")
    return text


def number(value, digits, lang):
    text = f"{value:,.{digits}f}"
    return text.replace(",", "\u202f").replace(".", ",") if lang == "fr" else text


def race():
    cases = json.loads((ROOT / "benchmarks/v0.5/prompt-4b.json").read_text())["cases"]
    names = {"silex-0.4": "Silex 0.4", "silex-0.5": "Silex 0.5", "mlx-lm": "MLX-LM"}
    return {c["prompt_tokens"]: {names[k]: median(c["engines"][k]["ttft_ms"]) for k in names} for c in cases}


def lanes(times, lang):
    longest = max(times.values())
    row = '<li class="lane {kind}"><span class="who">{who}</span><span class="track"><span class="slab" style="--share:{share:.4f}"></span></span><span class="time">{time}</span></li>'
    kinds = {"Silex 0.4": "before", "Silex 0.5": "now", "MLX-LM": "other"}
    return "\n".join(
        row.format(kind=kinds[who], who=who, share=ms / longest, time=number(ms, 0, lang) + " ms") for who, ms in times.items()
    )


def models(lang, small):
    rows = []
    for file, name, plan in MODELS:
        results = json.loads((ROOT / f"benchmarks/v0.4/{file}.json").read_text())["results"]
        run = results[plan]
        label = name if plan == "resident" else f"{name}, {small}"
        other = number(results["mlx_lm"]["median"]["decode_tps"], 1, lang) if plan == "resident" else ""
        cells = [number(run["peak_footprint_bytes"] / 2**30, 1, lang), number(run["median"]["decode_tps"], 1, lang), other]
        rows.append(f'<tr><th scope="row">{html.escape(label)}</th>' + "".join(f"<td>{c}</td>" for c in cells) + "</tr>")
    return "\n".join(rows)


def plain(text):
    return html.unescape(re.sub(r"<[^>]+>", "", text))


def structured(text, lang, page, links, version):
    author = {"@type": "Person", "@id": f"{links['site']}/#author", "name": "Taha Mesbahi"}
    if links["profiles"]:
        author |= {"url": links["profiles"][0], "sameAs": links["profiles"]}
    graph = [
        author,
        {
            "@type": ["SoftwareApplication", "SoftwareSourceCode"],
            "@id": f"{links['site']}/#silex",
            "name": "Silex",
            "description": text["description"],
            "url": page,
            "codeRepository": links["repository"],
            "programmingLanguage": ["Rust", "Metal Shading Language"],
            "applicationCategory": "DeveloperApplication",
            "operatingSystem": "macOS (Apple Silicon)",
            "softwareVersion": version,
            "license": f"{links['repository']}/blob/main/LICENSE",
            "image": f"{links['site']}/social.png",
            "offers": {"@type": "Offer", "price": 0, "priceCurrency": "EUR"},
            "author": {"@id": author["@id"]},
        },
        {
            "@type": "FAQPage",
            "inLanguage": lang,
            "mainEntity": [
                {"@type": "Question", "name": q, "acceptedAnswer": {"@type": "Answer", "text": plain(a)}} for q, a in text["faq"]
            ],
        },
    ]
    # "<" cannot close the script element once escaped.
    return json.dumps({"@context": "https://schema.org", "@graph": graph}, ensure_ascii=False).replace("<", "\\u003c")


def render(lang, links, version):
    text = json.loads((HERE / f"{lang}.json").read_text())
    template = (HERE / "page.html").read_text()
    page = f"{links['site']}/{LANGS[lang]}"
    other = "fr" if lang == "en" else "en"
    up = "../" if LANGS[lang] else ""
    times = race()
    name = '<strong>Taha MESBAHI</strong>'
    if links["linkedin"]:
        name = f'<a rel="me author" href="{links["linkedin"]}">{name}</a>'
    longest = max(times)
    values = {k: html.escape(v) if not k.endswith("_html") else v for k, v in text.items() if isinstance(v, str)} | {
        "lang": lang,
        "other_lang": other,
        "other_url": f"{up}{LANGS[other]}" or "./",
        "page": page,
        "site": links["site"],
        "up": up,
        "repository": links["repository"],
        "author": name,
        "linkedin_item": f'<li><a rel="me" href="{links["linkedin"]}">LinkedIn</a></li>' if links["linkedin"] else "",
        "version": version,
        "choices": "\n".join(
            f'<button type="button" data-tokens="{n}" aria-pressed="{str(n == longest).lower()}">{number(n, 0, lang)}</button>' for n in times
        ),
        "lanes": lanes(times[longest], lang),
        "race": html.escape(json.dumps(times)),
        "models": models(lang, text["small_cache"]),
        "faq_items": "\n".join(f"<h3>{html.escape(q)}</h3>\n<p>{a}</p>" for q, a in text["faq"]),
        "structured": structured(text, lang, page, links, version),
    }
    pattern = r"\{\{(\w+)\}\}"
    # Texts can use addresses, so substitute twice.
    for _ in range(2):
        template = re.sub(pattern, lambda m: values[m[1]], template)
    return template


def main():
    env = os.environ
    repository = f"{env.get('GITHUB_SERVER_URL', 'https://github.com')}/{env['GITHUB_REPOSITORY']}" if env.get("GITHUB_REPOSITORY") else None
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--site", type=lambda text: web_address(text).rstrip("/"), default=env.get("SITE_URL"), required=not env.get("SITE_URL"))
    parser.add_argument("--repository", type=lambda text: web_address(text).rstrip("/"), default=repository, required=not repository)
    parser.add_argument("--output", type=Path, default=ROOT / "_site")
    args = parser.parse_args()
    author = json.loads((HERE / "author.json").read_text())
    linkedin = web_address(author["linkedin"]) if author["linkedin"] else ""
    links = {
        "site": args.site,
        "repository": args.repository,
        "linkedin": linkedin,
        "profiles": [p for p in (linkedin, args.repository.rsplit("/", 1)[0]) if p],
    }
    version = re.search(r'^version = "([^"]+)"', (ROOT / "Cargo.toml").read_text(), re.M)[1]
    for lang, folder in LANGS.items():
        (args.output / folder).mkdir(parents=True, exist_ok=True)
        (args.output / folder / "index.html").write_text(render(lang, links, version))
    for source, name in ASSETS.items():
        shutil.copyfile(ROOT / source, args.output / name)
    alternates = "".join(f'<xhtml:link rel="alternate" hreflang="{l}" href="{args.site}/{f}"/>' for l, f in LANGS.items())
    urls = "".join(f"<url><loc>{args.site}/{f}</loc>{alternates}</url>" for f in LANGS.values())
    (args.output / "sitemap.xml").write_text(
        '<?xml version="1.0" encoding="UTF-8"?>\n<urlset xmlns="http://www.sitemaps.org/schemas/sitemap/0.9" '
        f'xmlns:xhtml="http://www.w3.org/1999/xhtml">{urls}</urlset>\n'
    )
    (args.output / "robots.txt").write_text(f"User-agent: *\nAllow: /\nSitemap: {args.site}/sitemap.xml\n")
    print(args.output)


if __name__ == "__main__":
    main()
