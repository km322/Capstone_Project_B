"""One-slide Q2 seven-week plan as .pptx (Keynote converts it to .key afterwards)."""
import sys
from pptx import Presentation
from pptx.util import Inches, Pt
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR

OUT = sys.argv[1]
INK = RGBColor(0x22, 0x22, 0x22)
QUIET = RGBColor(0x6B, 0x6B, 0x6B)
EDGE = RGBColor(0xC8, 0xC8, 0xC0)
GRID = RGBColor(0xE4, 0xE4, 0xE0)
ACCENTS = [RGBColor(0x2F, 0x6F, 0xD8), RGBColor(0x1F, 0x9D, 0x8A),
           RGBColor(0xD9, 0x8A, 0x1C), RGBColor(0x8A, 0x5C, 0xD1)]
FONT = "Helvetica Neue"

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
s = prs.slides.add_slide(prs.slide_layouts[6])


def text(x, y, w, h, runs, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP):
    """runs: list of paragraphs, each (text, size, bold, color)."""
    tb = s.shapes.add_textbox(x, y, w, h)
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = tf.margin_right = Inches(0.05)
    for i, (t, size, bold, color) in enumerate(runs):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        r = p.add_run()
        r.text = t
        r.font.size, r.font.bold, r.font.color.rgb, r.font.name = Pt(size), bold, color, FONT
    return tb


def line(x1, y1, x2, y2, color, width=1):
    c = s.shapes.add_connector(1, x1, y1, x2, y2)
    c.line.color.rgb = color
    c.line.width = Pt(width)


L, R = Inches(0.6), Inches(12.733)
text(L, Inches(0.35), R - L, Inches(0.7),
     [("Quarter 2 plan: train, fine-tune on CGYRO, review, then write", 30, True, INK)])
text(L, Inches(0.98), R - L, Inches(0.45),
     [("Seven weeks to a surrogate that performs like TGLF at a massive speed-up", 16, False, QUIET)])

# week ruler
week = (R - L) / 7
top, bot = Inches(1.6), Inches(6.25)
for i in range(8):
    line(L + int(week * i), top, L + int(week * i), bot, GRID)
for i in range(7):
    text(L + int(week * i), top, int(week), Inches(0.35),
         [(f"Week {i + 1}", 13, False, QUIET)], align=PP_ALIGN.CENTER)

phases = [
    (0, 2, "Weeks 1–2", "Train four models",
     ["Ketan: conditional VAE ensemble", "Jaden: neural network (MLP)",
      "Jay: TGLF-NN (Meneghini 2017)", "Together: TGLF-WINN (Cao 2026)",
      "All on ~1M TGLF runs, same split"]),
    (2, 2, "Weeks 3–4", "Fine-tune on CGYRO, pick the best",
     ["Each person fine-tunes their own model on the 43 SAT3 CGYRO cases",
      "Same leave-cases-out folds for all four",
      "End of Week 4: compare vs. TGLF-SAT2 (19–46% error) and pick the final model"]),
    (4, 1, "Week 5", "Final review",
     ["Mentor review", "Rerun full pipeline", "Freeze results", "Pick figures"]),
    (5, 2, "Weeks 6–7", "Poster and final report",
     ["Week 6: poster draft, mentor feedback, report outline",
      "Week 7: final report, reproducible repo, submit"]),
]
cy, ch = Inches(2.05), Inches(3.55)
pad = Inches(0.08)
for k, (start, n, when, name, bullets) in enumerate(phases):
    x = L + int(week * start) + pad
    w = int(week * n) - 2 * pad
    card = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, x, cy, w, ch)
    card.adjustments[0] = 0.05
    card.fill.solid()
    card.fill.fore_color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
    card.line.color.rgb = EDGE
    card.line.width = Pt(1.25)
    card.shadow.inherit = False
    bar = s.shapes.add_shape(MSO_SHAPE.RECTANGLE, x + Inches(0.18), cy + Inches(0.2), Inches(0.5), Inches(0.06))
    bar.fill.solid()
    bar.fill.fore_color.rgb = ACCENTS[k]
    bar.line.fill.background()
    bar.shadow.inherit = False
    body = [(when, 13, True, ACCENTS[k]), (name, 18, True, INK), ("", 6, False, INK)]
    body += [("• " + b, 14, False, INK) for b in bullets]
    tb = text(x + Inches(0.12), cy + Inches(0.32), w - Inches(0.24), ch - Inches(0.45), body)
    for p in tb.text_frame.paragraphs[3:]:
        p.space_after = Pt(6)

# gates
gy = Inches(6.25)
line(L, gy, R, gy, EDGE, 1.25)
gates = [(2, "Four models trained", False), (4, "Best model picked", False),
         (5, "Results frozen", False), (7, "Submit", True)]
d = Inches(0.24)
for at, label, main in gates:
    gx = L + int(week * at) - (d if at == 7 else d // 2)
    g = s.shapes.add_shape(MSO_SHAPE.DIAMOND, gx, gy - d // 2, d, d)
    g.fill.solid()
    g.fill.fore_color.rgb = ACCENTS[0] if main else RGBColor(0xEE, 0xEE, 0xEA)
    g.line.color.rgb = ACCENTS[0] if main else EDGE
    g.shadow.inherit = False
    lw = Inches(1.9)
    lx = gx + d - lw if at == 7 else gx + d // 2 - lw // 2
    text(lx, gy + Inches(0.18), lw, Inches(0.35),
         [(label, 13, main, INK if main else QUIET)],
         align=PP_ALIGN.RIGHT if at == 7 else PP_ALIGN.CENTER)

prs.save(OUT)
print("saved", OUT)
