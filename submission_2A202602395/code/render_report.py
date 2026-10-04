"""Xem/in REPORT.md trên A4 hai cột; HTML/PDF chỉ là bản xem, không nộp kèm.

python submission_2A202602395/code/render_report.py --out /tmp/report-preview.html
"""
from pathlib import Path
import argparse
import base64
import html
import re


def render(report_path, output_path):
    report_path = Path(report_path)

    def inline(text):
        text = html.escape(text)
        text = re.sub(r"\*\*(.*?)\*\*", r"<strong>\1</strong>", text)
        return re.sub(r"`(.*?)`", r"<code>\1</code>", text)

    blocks, paragraph, table = [], [], []

    def flush():
        if paragraph:
            blocks.append("<p>" + " ".join(inline(x) for x in paragraph) + "</p>")
            paragraph.clear()
        if table:
            rows = []
            for i, cells in enumerate(table):
                tag = "th" if i == 0 else "td"
                rows.append("<tr>" + "".join(f"<{tag}>{inline(c)}</{tag}>" for c in cells) + "</tr>")
            blocks.append("<table>" + "".join(rows) + "</table>")
            table.clear()

    for line in report_path.read_text().splitlines():
        if not line.strip():
            flush()
        elif line.startswith("|"):
            if paragraph:
                flush()
            cells = [x.strip() for x in line.strip("|").split("|")]
            if not all(re.fullmatch(r":?-+:?", x) for x in cells):
                table.append(cells)
        elif line.startswith("#"):
            flush()
            level = len(line) - len(line.lstrip("#"))
            blocks.append(f"<h{level}>{inline(line[level:].strip())}</h{level}>")
        elif match := re.fullmatch(r"!\[(.*?)\]\((.*?)\)", line):
            flush()
            encoded = base64.b64encode((report_path.parent / match[2]).read_bytes()).decode()
            blocks.append(f'<figure><img alt="{html.escape(match[1])}" src="data:image/png;base64,{encoded}"></figure>')
        else:
            if re.match(r"\d+\.", line):
                flush()
            paragraph.append(line)
    flush()
    title = blocks.pop(0)
    document = '''<!doctype html><html lang="vi"><meta charset="utf-8">
<title>Lab Day 1</title><style>
@page { size: A4; margin: 12mm; }
body { font: 10pt/1.26 "DejaVu Sans", Arial, sans-serif; color:#17202a; }
h1 { font-size:15pt; margin:0 0 12px; }
main { columns:2; column-gap:6mm; }
h2 { font-size:11pt; margin:12px 0 5px; break-after:avoid; }
h3 { font-size:10pt; margin:9px 0 4px; break-after:avoid; }
p { margin:0 0 7px; }
figure { margin:6px 0 10px; break-inside:avoid; }
img { width:100%; height:auto; }
table { width:100%; border-collapse:collapse; font-size:8pt; margin:8px 0; break-inside:avoid; }
th,td { padding:3px; border-bottom:1px solid #cad1d8; text-align:right; }
th { background:#e9eef5; } th:first-child,td:first-child { text-align:left; }
code { font-size:9pt; }
@media screen { body { max-width:186mm; margin:20px auto; } }
</style>'''
    Path(output_path).write_text(document + title + "<main>" + "\n".join(blocks) + "</main></html>")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    render(Path(__file__).resolve().parent.parent / "REPORT.md", args.out)
