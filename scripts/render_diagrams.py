"""Render the Mermaid diagrams in docs/*.md to PNG (for slides and the Word report).

    npm install --prefix /tmp/mm mermaid@11          # once
    pip install playwright                           # uses an installed Chrome / Chromium
    python scripts/render_diagrams.py --mermaid /tmp/mm/node_modules/mermaid/dist/mermaid.min.js

A diagram is picked up when its ```mermaid block follows a line `<!-- diagram: NAME -->`;
the ER diagram comes from docs/reference/er.md (generated). Output: docs/img/NAME.png.
"""
import argparse
import asyncio
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"


def collect():
    out = {}
    for md in DOCS.glob("*.md"):
        for m in re.finditer(r"<!-- diagram: ([\w-]+) -->\s*```mermaid\n(.*?)```", md.read_text(encoding="utf-8"), re.S):
            out[m.group(1)] = m.group(2)
    er = DOCS / "reference" / "er.md"
    if er.is_file():
        m = re.search(r"```mermaid\n(.*?)```", er.read_text(encoding="utf-8"), re.S)
        if m:
            out["er"] = m.group(1)
    return out


async def render(diagrams, mermaid_js, chrome, scale=2):
    from playwright.async_api import async_playwright
    js = Path(mermaid_js).read_text(encoding="utf-8")
    (DOCS / "img").mkdir(exist_ok=True)
    async with async_playwright() as p:
        b = await p.chromium.launch(**({"executable_path": chrome} if chrome else {}))
        page = await b.new_page(device_scale_factor=scale, viewport={"width": 1800, "height": 1200})
        await page.set_content("<html><body style='margin:0;background:white'><div id=o></div></body></html>")
        await page.add_script_tag(content=js)
        await page.evaluate("mermaid.initialize({startOnLoad:false, theme:'default', er:{layoutDirection:'TB'},"
                            "flowchart:{htmlLabels:true}, fontFamily:'Arial'})")
        for name, src in diagrams.items():
            svg = await page.evaluate("async ([n, s]) => (await mermaid.render('d'+n.replace(/-/g,''), s)).svg",
                                      [name, src])
            await page.evaluate("""s => { const o = document.getElementById('o'); o.innerHTML = s;
                o.style.display = 'inline-block'; o.style.padding = '16px';
                const g = o.querySelector('svg'); const vb = g.viewBox.baseVal;
                g.style.maxWidth = 'none'; g.setAttribute('width', vb.width); g.setAttribute('height', vb.height); }""",
                                svg)
            el = await page.query_selector("#o")
            await el.screenshot(path=str(DOCS / "img" / f"{name}.png"))
            from PIL import Image
            im = Image.open(DOCS / "img" / f"{name}.png")
            if max(im.size) > 3200:                      # keep files slide-friendly
                k = 3200 / max(im.size)
                im.resize((int(im.width * k), int(im.height * k)), Image.LANCZOS).save(DOCS / "img" / f"{name}.png")
            print("rendered", name)
        await b.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mermaid", required=True, help="path to mermaid.min.js (npm package mermaid, dist/)")
    ap.add_argument("--chrome", default=None, help="Chrome / Chromium executable if Playwright's is not installed")
    a = ap.parse_args()
    asyncio.run(render(collect(), a.mermaid, a.chrome))


if __name__ == "__main__":
    main()
