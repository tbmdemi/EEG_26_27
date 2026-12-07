# Xuất lời nói EN/VI trong \note của slides.tex ra script_en_vi.docx.
# Chạy: python make_script_docx.py (cần python-docx). Số slide khớp số thứ tự frame trong PDF.
import re
from pathlib import Path

from docx import Document
from docx.shared import Pt, RGBColor

here = Path(__file__).parent
tex = (here / "slides.tex").read_text(encoding="utf-8")
body = tex.split(r"\begin{document}")[1]

doc = Document()
doc.styles["Normal"].font.name = "Arial"
doc.styles["Normal"].font.size = Pt(12)
doc.add_heading("Presentation script / Lời thuyết trình", 0)
doc.add_paragraph(
    "Can a computer spot the P300 in one EEG trial? Classical machine learning vs deep learning "
    "on the Nencki-Symfonia visual oddball data.\n"
    "Each slide has an English script (EN) and a Vietnamese script (VI). Slide numbers match slides.pdf."
)

# Mỗi frame: tiêu đề lấy từ {...} sau \begin{frame}, hoặc từ dòng "%% script-title:" ngay trước nó.
pattern = re.compile(
    r"(?:%% script-title: (?P<alt>[^\n]*)\n)?\\begin\{frame\}(?:\[[^\]]*\])?(?:\{(?P<title>[^\n]*?)\})?\n"
    r"(?P<frame>.*?)\\end\{frame\}",
    re.DOTALL,
)
n = 0
for n, m in enumerate(pattern.finditer(body), start=1):
    title = (m.group("title") or m.group("alt") or "").replace(r"\%", "%")
    note = re.search(r"\\note\{(.*?)\}\s*$", m.group("frame"), re.DOTALL)
    assert title and note, f"slide {n} thiếu tiêu đề hoặc note"
    en, vi = note.group(1).split("VI:")
    assert en.strip().startswith("EN:"), f"slide {n}"
    doc.add_heading(f"Slide {n}. {title}", 1)
    for label, text, color in [("EN", en.strip()[3:], "2F5FB3"), ("VI", vi, "B8641C")]:
        p = doc.add_paragraph()
        run = p.add_run(f"{label}: ")
        run.bold = True
        run.font.color.rgb = RGBColor.from_string(color)
        p.add_run(text.strip())

# Phần hỏi đáp: đọc qa_en_vi.md, mỗi câu mở đầu bằng "## ", sau đó dòng "EN:" và dòng "VI:".
doc.add_page_break()
doc.add_heading("Possible questions / Câu hỏi có thể gặp", 0)
qa = (here / "qa_en_vi.md").read_text(encoding="utf-8").split("\n## ")[1:]
for i, item in enumerate(qa, start=1):
    question, *lines = item.strip().split("\n")
    answers = dict(line.split(": ", 1) for line in lines if line.startswith(("EN: ", "VI: ")))
    assert set(answers) == {"EN", "VI"}, f"câu {i} thiếu EN hoặc VI"
    doc.add_heading(f"Q{i}. {question}", 2)
    for label, color in [("EN", "2F5FB3"), ("VI", "B8641C")]:
        p = doc.add_paragraph()
        run = p.add_run(f"{label}: ")
        run.bold = True
        run.font.color.rgb = RGBColor.from_string(color)
        p.add_run(answers[label])

out = here / "script_en_vi.docx"
doc.save(out)
print("saved", out, n, "slides,", len(qa), "questions")
