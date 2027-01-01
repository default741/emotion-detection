"""Convert the Markdown whitepaper to PDF with an installed Chromium browser."""

from __future__ import annotations

import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import markdown

DOCS = Path(__file__).resolve().parents[1] / "docs"
REPOSITORY = "https://github.com/default741/emotion-detection/blob/main/"
BROWSERS = (
    "msedge",
    "google-chrome",
    "chromium",
    "chrome",
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
    "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome",
)
CSS = """
@page { size: A4; margin: 20mm 19mm 18mm;
  @bottom-center { content: counter(page); font: 9pt Georgia, serif; color: #666 } }
body { font: 10.5pt/1.5 Georgia, 'Times New Roman', serif; color: #191919; margin: 0;
  font-variant-numeric: lining-nums }
h1, h2, h3, th { font-family: 'Segoe UI', Helvetica, Arial, sans-serif }
h1 { font-size: 20pt; line-height: 1.25; margin: 0 0 6pt }
h2 { font-size: 14pt; margin: 18pt 0 6pt; break-after: avoid }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; break-after: avoid }
p, ul, ol { margin: 0 0 8pt } li { margin-bottom: 3pt }
a { color: #1b64be; text-decoration: none }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 12pt;
  font-size: 9.2pt; break-inside: avoid }
th { text-align: left; border-bottom: 1.2pt solid #191919 }
th, td { padding: 3.5pt 6pt; vertical-align: top } td { border-bottom: .5pt solid #ddd }
figure { margin: 8pt 0 12pt; break-inside: avoid; text-align: center }
figure img { max-width: 100%; max-height: 95mm }
figcaption { font-size: 9pt; color: #555; text-align: left; margin-top: 3pt }
code { font: 9pt Consolas, monospace; background: #f4f4f4; padding: 0 2pt }
"""


def find_browser() -> str:
    """Return the first available Chromium-based browser."""
    for name in BROWSERS:
        found = shutil.which(name) or (name if Path(name).is_file() else None)
        if found:
            return found
    sys.exit("No Chromium-based browser found (Edge, Chrome or Chromium)")


def to_html(source: Path) -> str:
    """Render Markdown, turning images into captioned figures."""
    body = markdown.markdown(
        source.read_text(encoding="utf-8"), extensions=["tables", "sane_lists"]
    )
    body = re.sub(
        r'<p><img alt="([^"]*)" src="([^"]*)" />\s*<em>(.*?)</em></p>',
        r'<figure><img alt="\1" src="\2"><figcaption>\3</figcaption></figure>',
        body,
        flags=re.DOTALL,
    )
    # Relative document links would be dead in a downloaded PDF.
    body = re.sub(
        r'href="(?!https?:|#|mailto:)([^"]+)"', rf'href="{REPOSITORY}docs/\1"', body
    )
    title = re.search(r"<h1>(.*?)</h1>", body)
    return (
        f'<!doctype html><html lang="en"><head><meta charset="utf-8">'
        f"<title>{title.group(1) if title else source.stem}</title>"
        f'<base href="{source.parent.as_uri()}/"><style>{CSS}</style></head>'
        f"<body>{body}</body></html>"
    )


def main() -> None:
    """Build docs/whitepaper.pdf."""
    source, target = DOCS / "whitepaper.md", DOCS / "whitepaper.pdf"
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
        page = Path(folder) / "whitepaper.html"
        page.write_text(to_html(source), encoding="utf-8")
        subprocess.run(
            [
                find_browser(),
                "--headless=new",
                "--disable-gpu",
                f"--user-data-dir={Path(folder) / 'profile'}",
                "--allow-file-access-from-files",
                "--no-pdf-header-footer",
                f"--print-to-pdf={target}",
                page.as_uri(),
            ],
            check=True,
            capture_output=True,
            timeout=90,
        )
    print(f"Wrote {target}")


if __name__ == "__main__":
    main()
