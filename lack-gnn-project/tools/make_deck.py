"""Build presentation/LACK_GNN_Study.pptx locally (python-pptx). All numbers come from the saved
run records / CSVs read in this project (artifacts/metrics/*). Run: python tools/make_deck.py"""
import os

from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_LABEL_POSITION
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import PP_ALIGN, MSO_ANCHOR
from pptx.util import Inches, Pt

OUT = os.path.join(os.path.dirname(__file__), "..", "presentation", "LACK_GNN_Study.pptx")
C = {k: RGBColor.from_string(v) for k, v in {
    "ink": "14202E", "soft": "4A5668", "paper": "F4F6F9", "paper2": "E4E9F0", "card": "FBFCFD",
    "accent": "1F63B8", "accentL": "8DBBF2", "good": "137A3B", "bad": "B3302C", "code": "0F1B2A",
    "codefg": "E4ECF5", "codecm": "8FB0D1", "dcard": "1D2C3E", "dsoft": "B9C6D6",
    "rgcn": "2A78D6", "distmult": "E8833A", "transe": "17A589", "gcn": "E0A100", "pop": "D66A98", "popularity": "D66A98"}.items()}
HEAD, BODY, MONO = "Segoe UI Semibold", "Segoe UI", "Consolas"
MODELS = [("popularity", "Popularity"), ("transe", "TransE"), ("distmult", "DistMult"), ("gcn", "GCN (untyped)"), ("rgcn", "R-GCN")]

prs = Presentation()
prs.slide_width, prs.slide_height = Inches(13.333), Inches(7.5)
BLANK = prs.slide_layouts[6]
W = 13.333
L, R = 0.75, 0.75
CW = W - L - R
page = [0]


def slide(dark=False, notes=""):
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = C["ink"] if dark else C["paper"]
    page[0] += 1
    if page[0] > 1:
        text(s, L, 7.0, 6, 0.3, "LACK GNN study", 11, C["dsoft"] if dark else C["soft"])
        text(s, W - R - 1, 7.0, 1, 0.3, str(page[0]), 11, C["dsoft"] if dark else C["soft"], align=PP_ALIGN.RIGHT)
    if notes:
        s.notes_slide.notes_text_frame.text = notes
    s._dark = dark
    return s


def text(s, x, y, w, h, paras, size=18, color=None, font=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=1.15, space_after=0):
    """paras: str | list of str | list of list of (text, opts) runs."""
    tb = s.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    if isinstance(paras, str):
        paras = [paras]
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = spacing
        p.space_after = Pt(space_after)
        runs = [(para, {})] if isinstance(para, str) else para
        for t, o in runs:
            r = p.add_run()
            r.text = t
            f = r.font
            f.size = Pt(o.get("size", size))
            f.name = o.get("font", font)
            f.bold = o.get("bold", bold)
            f.italic = o.get("italic", False)
            f.color.rgb = o.get("color", color if color is not None else (C["paper"] if getattr(s, "_dark", False) else C["ink"]))
    return tb


def header(s, eyebrow, title, y=0.55):
    dark = getattr(s, "_dark", False)
    text(s, L, y, CW, 0.35, eyebrow.upper(), 12, C["accentL"] if dark else C["accent"], font=MONO, bold=True)
    text(s, L, y + 0.38, CW, 0.9, title, 32, font=HEAD)


def box(s, x, y, w, h, fill, radius=0.06, line=None):
    sh = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE, Inches(x), Inches(y), Inches(w), Inches(h))
    sh.adjustments[0] = radius
    sh.fill.solid()
    sh.fill.fore_color.rgb = fill
    if line:
        sh.line.color.rgb = line
        sh.line.width = Pt(1)
    else:
        sh.line.fill.background()
    sh.shadow.inherit = False
    return sh


def card(s, x, y, w, h, tag=None, title=None, body=None, body_size=14, title_size=19, fill=None):
    dark = getattr(s, "_dark", False)
    box(s, x, y, w, h, fill or (C["dcard"] if dark else C["card"]), radius=0.05)
    cy = y + 0.22
    if tag:
        text(s, x + 0.25, cy, w - 0.5, 0.3, tag, 11, C["accentL"] if dark else C["accent"], font=MONO, bold=True)
        cy += 0.34
    if title:
        text(s, x + 0.25, cy, w - 0.5, 0.5, title, title_size, font=HEAD)
        cy += 0.5 if title_size < 24 else 0.75
    if body:
        text(s, x + 0.25, cy, w - 0.5, h - (cy - y) - 0.15, body, body_size, C["dsoft"] if dark else C["soft"], spacing=1.2, space_after=4)


def code(s, x, y, w, h, src, size=12.5):
    box(s, x, y, w, h, C["code"], radius=0.03)
    paras = []
    for line in src.strip("\n").split("\n"):
        if "#" in line and not line.strip().startswith(("'", '"')):
            i = line.index("#")
            pre, cm = line[:i], line[i:]
            runs = ([(pre, {"color": C["codefg"]})] if pre else []) + [(cm, {"color": C["codecm"]})]
        else:
            runs = [(line if line else " ", {"color": C["codefg"]})]
        paras.append(runs)
    text(s, x + 0.25, y + 0.2, w - 0.4, h - 0.3, paras, size, font=MONO, spacing=1.05)


def table(s, x, y, w, rows, widths, size=13, row_h=0.36, bold_cells=(), hl_row=None):
    t = s.shapes.add_table(len(rows), len(rows[0]), Inches(x), Inches(y), Inches(w), Inches(row_h * len(rows))).table
    for j, cw in enumerate(widths):
        t.columns[j].width = Inches(cw)
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            cell.text = ""
            cell.margin_left = cell.margin_right = Inches(0.08)
            cell.margin_top = cell.margin_bottom = Inches(0.03)
            cell.fill.solid()
            cell.fill.fore_color.rgb = C["paper2"] if i == 0 else (RGBColor.from_string("DCE8F7") if i == hl_row else C["card"])
            p = cell.text_frame.paragraphs[0]
            r = p.add_run()
            r.text = str(val)
            r.font.size = Pt(size - 1 if i == 0 else size)
            r.font.name = MONO if i == 0 else BODY
            r.font.bold = i == 0 or (i, j) in bold_cells
            r.font.color.rgb = C["soft"] if i == 0 else C["ink"]
            if j > 0 and i > 0 and _numeric(val):
                p.alignment = PP_ALIGN.RIGHT
    return t


def _numeric(v):
    import re
    return bool(re.fullmatch(r"[+\-−]?[\d,]*\.?\d+%?|[\d,]+( · [\d,]+)+", str(v).strip()))


def bar_chart(s, x, y, w, h, cats, series, colors, fmt="0.000", per_point=False, legend=True, maxv=None, gap=60, axis_fmt="0.00"):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals)
    ch = s.shapes.add_chart(XL_CHART_TYPE.COLUMN_CLUSTERED, Inches(x), Inches(y), Inches(w), Inches(h), cd).chart
    ch.font.size = Pt(12)
    ch.font.name = BODY
    ch.font.color.rgb = C["soft"]
    plot = ch.plots[0]
    plot.gap_width = gap
    plot.overlap = -10
    plot.has_data_labels = True
    dl = plot.data_labels
    dl.number_format, dl.number_format_is_linked = fmt, False
    dl.position = XL_LABEL_POSITION.OUTSIDE_END
    dl.font.size = Pt(12)
    dl.font.color.rgb = C["ink"]
    for i, ser in enumerate(plot.series):
        ser.format.fill.solid()
        ser.format.fill.fore_color.rgb = colors[i] if not per_point else colors[0]
        if per_point:
            for j, col in enumerate(colors):
                pt = ser.points[j]
                pt.format.fill.solid()
                pt.format.fill.fore_color.rgb = col
    va = ch.value_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = C["paper2"]
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(11)
    va.tick_labels.number_format, va.tick_labels.number_format_is_linked = axis_fmt, False
    if maxv:
        va.maximum_scale = maxv
    va.minimum_scale = 0 if min(min(v) for _, v in series) >= 0 else None
    ca = ch.category_axis
    ca.tick_labels.font.size = Pt(12)
    ca.format.line.color.rgb = C["paper2"]
    ch.has_legend = legend and len(series) > 1
    if ch.has_legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(12)
    return ch


def bullets(s, x, y, w, h, items, size=17):
    paras = []
    for it in items:
        if isinstance(it, tuple):
            paras.append([("• ", {"color": C["accent"], "bold": True}), (it[0], {"bold": True}), (it[1], {})])
        else:
            paras.append([("• ", {"color": C["accent"], "bold": True}), (it, {})])
    text(s, x, y, w, h, paras, size, spacing=1.2, space_after=9)


# ============================== 1 · COVER ==============================
s = slide(True, "This deck walks through the whole study: the question, the data, how we hid facts fairly, the five models, "
          "the code, and the results. The four numbers are the headline: about 28 thousand actors, about 46 thousand "
          "documented relationships, five models each run five times, and R-GCN coming out about ten percent better "
          "than the best conventional model.")
text(s, L, 0.9, CW, 0.4, "RESEARCH STUDY · LACK KNOWLEDGE GRAPH v1.1", 13, C["accentL"], font=MONO, bold=True)
text(s, L, 1.4, 11.2, 2.4, "Predicting missing links in a climate-lobbying network with graph neural networks", 44, font=HEAD, spacing=1.0)
text(s, L, 4.05, 10.5, 1.0, "Does a relational graph convolutional network (R-GCN) beat standard knowledge-graph models "
     "at recovering hidden relationships?", 20, C["dsoft"])
for i, (n, lab) in enumerate([("27,945", "people and organisations"), ("46,489", "documented relationships"),
                              ("5 × 5", "models × repeated runs"), ("+10%", "R-GCN over the best baseline")]):
    text(s, L + i * 3.0, 5.3, 2.8, 0.7, n, 36, C["accentL"], font=HEAD)
    text(s, L + i * 3.0, 6.05, 2.8, 0.5, lab, 14, C["dsoft"])

# ============================== 2 · ROADMAP ==============================
s = slide(notes="The study ran in six phases. The first three are about the data: checking it, preparing it fairly and "
          "understanding its shape. Phase four trains the five models; phase five checks whether the result is real. "
          "Phase six, the detailed analysis of where R-GCN helps, is built and ready to run.")
header(s, "Roadmap", "Six phases, one question")
ph = [("Phase 1 · Audit", "Check the data", "Parse all 966,880 triples; reconcile every published count."),
      ("Phase 2 · Prepare", "Clean facts, fair splits", "Standard directions, duplicate groups, 5 seeds × 2 duplicate rules."),
      ("Phase 3 · Explore", "Understand the shape", "Degrees, components, communities, test-set bias."),
      ("Phase 4 · Model", "Train five models", "Popularity, DistMult, TransE, R-GCN, untyped GCN."),
      ("Phase 5 · Compare", "Is the win real?", "Paired tests, bootstrap ranges, strict-split rerun."),
      ("Phase 6 · Analyse (next)", "Where it helps", "Connectedness, hard questions, examples with sources.")]
for i, (tg, ti, bo) in enumerate(ph):
    card(s, L + (i % 3) * 4.0, 1.85 + (i // 3) * 2.45, 3.8, 2.25, tg, ti, bo, body_size=15)

# ============================== 3 · QUESTION ==============================
s = slide(notes="A knowledge graph stores facts as head, relation, tail. Real graphs are incomplete, so link prediction "
          "asks which facts are probably true but missing. Our question was fixed before any experiment ran, and we added "
          "a second question: if R-GCN wins, is it because of the graph or because of the relation types?")
header(s, "The question", "What we set out to answer")
text(s, L, 1.75, 6.0, 3.0, [
    "A knowledge graph stores facts as three-part sentences:",
    [("(Person A, memberOf, Think tank B)", {"font": MONO, "color": C["accent"], "size": 17})],
    [("(Think tank B, fundedBy, Foundation C)", {"font": MONO, "color": C["accent"], "size": 17})],
    "Every real knowledge graph is incomplete. Link prediction asks which facts are probably true but missing, so "
    "investigators know where to look."], 18, spacing=1.25, space_after=10)
box(s, 7.2, 1.75, 5.38, 2.6, C["paper2"], 0.05)
text(s, 7.5, 1.95, 4.8, 0.3, "PRIMARY QUESTION (PRE-REGISTERED)", 11, C["accent"], font=MONO, bold=True)
text(s, 7.5, 2.35, 4.8, 1.9, "Does R-GCN, which treats each kind of relationship differently, predict held-out "
     "relationships in LACK better than established knowledge-graph embedding models?", 18, font=HEAD, spacing=1.15)
box(s, 7.2, 4.55, 5.38, 1.9, C["card"], 0.05)
text(s, 7.5, 4.75, 4.8, 0.3, "SECONDARY QUESTION", 11, C["accent"], font=MONO, bold=True)
text(s, 7.5, 5.12, 4.8, 1.3, "If it wins, is that because it uses the graph, or because it uses the relation types? "
     "Tested with an untyped GCN.", 16, C["soft"])

# ============================== 4 · ANSWER ==============================
s = slide(True, "The short answer is yes, modestly. R-GCN won all five runs: test MRR 0.123 against DistMult's 0.112. "
          "It also held on the stricter split. And the untyped GCN did no better than DistMult, so the gain comes from "
          "relation types, not from the graph alone.")
header(s, "Short answer", "Yes, modestly, and the relation types are why")
stats = [("0.123", "R-GCN test MRR", "vs 0.112 for DistMult, the best baseline"),
         ("5 / 5", "seeds won", "paired t-test p = 0.002; 95% range +0.008 to +0.014"),
         ("0.110", "untyped GCN", "no better than DistMult: the graph alone doesn't help"),
         ("5 / 5", "on the strict split", "lead +0.012, p = 0.018; result doesn't depend on duplicate rule")]
for i, (n, a, b) in enumerate(stats):
    x = L + (i % 2) * 6.0
    yy = 1.9 + (i // 2) * 2.35
    card(s, x, yy, 5.8, 2.1)
    text(s, x + 0.3, yy + 0.25, 2.6, 0.9, n, 44, C["accentL"], font=HEAD)
    text(s, x + 2.9, yy + 0.35, 2.7, 0.4, a, 18, font=HEAD)
    text(s, x + 2.9, yy + 0.8, 2.7, 1.2, b, 14, C["dsoft"])

# ============================== 5 · DATA: LACK ==============================
s = slide(notes="LACK is built by the ClimateSense project. It maps actors involved in lobbying against climate science "
          "and policy, from three watchdog sources. Every fact carries a receipt: source URL, which source, dates and a "
          "sentence describing it. We never fed that sentence to the models, because it states the answer outright.")
header(s, "Phase 1 · The data", "LACK: who connects to whom in lobbying")
text(s, L, 1.75, 6.2, 4.6, [
    "Built by the ClimateSense research project. Version 1.1, published 5 October 2026; the downloaded file's SHA-256 "
    "fingerprint is recorded for reproducibility.",
    "Facts were extracted from three watchdog sources: DeSmog (most facts, almost all funding and sponsorship), "
    "LobbyMap and InfluenceMap.",
    "Every documented fact has a statement record: source page, source name, dates where known, and a sentence that "
    "states the fact. The sentences are never shown to the models."], 17, C["soft"], spacing=1.25, space_after=12)
for i, (n, lab) in enumerate([("10,370", "persons"), ("17,604", "organisations (collectives)"), ("29", "typed as both"),
                              ("27,945", "unique entities")]):
    x = 7.3 + (i % 2) * 2.7
    yy = 1.8 + (i // 2) * 1.75
    card(s, x, yy, 2.55, 1.55)
    text(s, x + 0.25, yy + 0.25, 2.2, 0.6, n, 28, C["accent"], font=HEAD)
    text(s, x + 0.25, yy + 0.9, 2.2, 0.5, lab, 13, C["soft"])
box(s, 7.3, 5.4, 5.25, 1.15, C["paper2"], 0.06)
text(s, 7.55, 5.55, 4.8, 0.9, "Licence: treated as CC BY-NC 4.0 (credit, no commercial use), the stricter of the two "
     "licences shown on LACK's site.", 14, C["soft"])

# ============================== 6 · RELATIONS ==============================
s = slide(notes="Thirteen relation types. We predict the eight specific ones with at least 500 facts. associatedWith is a "
          "catch-all parent, so predicting it would leak answers from the specific relations; the rare ones have too "
          "few facts to test fairly; hasMember is memberOf read backwards, so we merged them.")
header(s, "Phase 1 · The data", "Thirteen relation types; we predict eight")
rows = [["Relation", "Meaning", "Published", "Role"],
        ["memberOf", "belongs to a group or network", "13,427", "predicted"],
        ["contributedTo", "contributed to an outlet or report", "6,722", "predicted"],
        ["leadsAt", "holds a leadership role at", "5,639", "predicted"],
        ["employedBy", "works for", "5,463", "predicted"],
        ["fundedBy", "receives money from", "5,210", "predicted"],
        ["associatedWith", "catch-all parent relation", "3,216", "context only"],
        ["sponsored", "sponsored an event or group", "3,171", "predicted"],
        ["hasPartner", "partnership (works both ways)", "2,515", "predicted"],
        ["derivedFrom", "grew out of another organisation", "1,922", "predicted"],
        ["founded · acquired · organised", "rare", "73 · 37 · 13", "context only"],
        ["hasMember", "memberOf read backwards", "42", "merged"]]
table(s, L, 1.75, 7.6, rows, [2.3, 3.0, 1.2, 1.1], size=12, row_h=0.39)
card(s, 8.65, 1.75, 3.93, 1.5, "Why context only", None, "associatedWith is implied by the specific relations, so testing it "
     "would leak answers.", body_size=14)
card(s, 8.65, 3.4, 3.93, 1.35, "Too rare", None, "founded, acquired and organised have under 100 facts each.", body_size=14)
card(s, 8.65, 4.9, 3.93, 1.5, "Merged", None, "“A hasMember B” is the same fact as “B memberOf A”.", body_size=14)

# ============================== 7 · AUDIT ==============================
s = slide(notes="We parsed the whole file and compared it with LACK's published statistics. Entities, statements and "
          "total triples match exactly. The asserted gap is entirely derivedFrom, which looks double-counted; the "
          "inferred gap is facts that are both documented and inferred. Every triple in the file was accounted for.")
header(s, "Phase 1 · Audit", "Every published count, checked against the file")
rows = [["Quantity", "Published", "In the file", "Explanation"],
        ["Entities", "27,945", "27,945", "match"],
        ["Statement records", "51,848", "51,848", "match"],
        ["Asserted facts", "47,450", "46,489", "all of the gap is derivedFrom: 961 vs 1,922 (double count)"],
        ["Inferred facts", "125,352", "124,029", "1,323 facts are both documented and inferred"],
        ["Total triples", "966,880", "966,880", "match"]]
table(s, L, 1.8, CW, rows, [2.4, 1.6, 1.6, 6.23], size=15, row_h=0.5)
text(s, L, 5.0, CW, 1.6, [
    [("Most of the 966,880 triples are bookkeeping: ", {"bold": True}),
     ("statement records, labels, and links to outside databases such as Wikidata. Only about 170 thousand are "
      "relationship triples, and of those 46,489 are unique documented facts.", {})],
    [("Inferred facts add no new knowledge: ", {"bold": True}),
     ("all 124,029 follow from the ontology's rules (inverses, symmetry, parent relations), and none are missing.", {})]],
     16, C["soft"], spacing=1.25, space_after=10)

# ============================== 8 · SHAPE ==============================
s = slide(notes="Most entities appear in a single fact, so there is little to learn about them, and absolute scores are low. "
          "But the network is one big connected, clustered web, so neighbours carry useful hints. That's exactly what a "
          "graph neural network is designed to use.")
header(s, "Phase 3 · Explore", "Sparse, connected and clustered")
for i, (n, lab) in enumerate([("73%", "of entities appear in only one fact (20,387)"),
                              ("96.6%", "of entities sit in one giant connected web"),
                              ("464", "links on the most-connected entity"),
                              ("73", "tight communities; modularity 0.775")]):
    card(s, L + i * 3.0, 1.85, 2.8, 2.1)
    text(s, L + i * 3.0 + 0.25, 2.05, 2.4, 0.8, n, 36, C["accent"], font=HEAD)
    text(s, L + i * 3.0 + 0.25, 2.95, 2.4, 0.9, lab, 14, C["soft"])
bullets(s, L, 4.35, CW, 2.4, [
    ("Why scores are low: ", "an entity known from one fact gives a model almost nothing to learn from."),
    ("Why a GNN can help: ", "it borrows information from neighbours, and strong clustering makes neighbours informative."),
    ("Why the test set is biased: ", "facts about entities seen nowhere else must stay in training, so test favours "
     "better-connected actors.")], 17)

# ============================== 9 · TASK ==============================
s = slide(notes="Every hidden fact becomes two questions: one with the tail blank and one with the head blank. The model "
          "scores every candidate and sorts them, and we record where the true answer landed.")
header(s, "The task", "A question with one blank, scored by rank")
card(s, L, 1.85, 5.9, 1.2, None, None, None)
text(s, L + 0.3, 2.1, 5.4, 0.8, [[("Hidden fact:  ", {"bold": True}), ("(Person A, memberOf, Network N)", {"font": MONO, "color": C["accent"]})]], 18)
card(s, L, 3.25, 2.85, 1.9, "Tail question", None, None)
text(s, L + 0.25, 3.95, 2.5, 1.1, [[("(Person A, memberOf, ?)", {"font": MONO, "size": 14})], "Which group is A in?"], 15, C["soft"], space_after=6)
card(s, L + 3.05, 3.25, 2.85, 1.9, "Head question", None, None)
text(s, L + 3.3, 3.95, 2.5, 1.1, [[("(?, memberOf, Network N)", {"font": MONO, "size": 14})], "Who is a member of N?"], 15, C["soft"], space_after=6)
text(s, 7.2, 1.85, 5.4, 4.6, [
    [("1. ", {"bold": True, "color": C["accent"]}), ("The model gives a score to every possible answer: thousands of entities.", {})],
    [("2. ", {"bold": True, "color": C["accent"]}), ("Answers are sorted from most to least plausible.", {})],
    [("3. ", {"bold": True, "color": C["accent"]}), ("We record the rank of the true answer.", {})],
    [("4. ", {"bold": True, "color": C["accent"]}), ("Ranks become scores: MRR and Hits@k.", {})],
    "Each test set has about 2,100 hidden facts, so 4,236 questions per seed."], 18, spacing=1.25, space_after=14)

# ============================== 10 · RANKING ==============================
s = slide(notes="Three fairness rules apply to every model. Filtered ranking: other correct answers are set aside before "
          "counting. Only sensible candidates by entity type. Ties count half, so a lazy model scoring everything "
          "equally cannot look perfect.")
header(s, "The task", "Three fairness rules, identical for every model")
lst = [("1", "Foundation K", "another known funder → set aside"), ("2", "Trust Q", "the hidden answer → rank 1"),
       ("3", "Fund M", "not a known funder"), ("4", "Institute V", "not a known funder")]
text(s, L, 1.8, 5.6, 0.4, "Example: (Org X, fundedBy, ?), model's top 4", 15, C["soft"])
for i, (r, n, why) in enumerate(lst):
    yy = 2.25 + i * 0.68
    box(s, L, yy, 5.6, 0.56, RGBColor.from_string("DCEFE2") if i == 1 else C["card"], 0.15)
    text(s, L + 0.2, yy + 0.12, 0.4, 0.35, r if i != 0 else "–", 15, C["soft"], font=MONO)
    text(s, L + 0.65, yy + 0.12, 2.0, 0.35, n, 15, bold=True)
    text(s, L + 2.6, yy + 0.14, 2.9, 0.35, why, 13, C["soft"])
text(s, L, 5.05, 5.6, 1.2, "Without filtering, Trust Q would be rank 2 and the model would be punished for knowing "
     "another true funder.", 14, C["soft"])
card(s, 7.0, 1.8, 5.58, 1.45, "Rule 1 · Filtered ranking", None, "Other known true answers (in any split, or inferred) are "
     "removed before counting the rank.", body_size=14)
card(s, 7.0, 3.4, 5.58, 1.45, "Rule 2 · Sensible candidates", None, "Only entity types seen in that slot during training, "
     "e.g. only organisations as funders.", body_size=14)
card(s, 7.0, 5.0, 5.58, 1.45, "Rule 3 · Ties count half", None, "rank = 1 + (# scored higher) + (# tied) ÷ 2, so constant "
     "scores can't fake rank 1.", body_size=14)

# ============================== 11 · METRICS ==============================
s = slide(notes="MRR is the average of one over rank. Rank one counts one, rank two a half, rank ten a tenth. Hits at k is "
          "the share of questions answered in the top k. Micro averages over all questions; macro averages each relation "
          "first so small relations count equally.")
header(s, "The task", "Turning ranks into scores")
rows = [["Question", "Rank of true answer", "1 ÷ rank", "In top 10?"], ["Q1", "1", "1.00", "yes"], ["Q2", "4", "0.25", "yes"],
        ["Q3", "20", "0.05", "no"], ["Average", "", "MRR = 0.43", "Hits@10 = 67%"]]
table(s, L, 1.85, 6.2, rows, [1.3, 2.0, 1.4, 1.5], size=15, row_h=0.5, hl_row=4)
card(s, L, 4.65, 2.95, 1.8, "MRR", None, "Mean reciprocal rank. Rewards getting the answer near the top.", body_size=14)
card(s, L + 3.15, 4.65, 3.05, 1.8, "Hits@k", None, "Share of questions with the answer in the top k (1, 3, 10).", body_size=14)
card(s, 7.3, 1.85, 5.28, 2.15, "Micro average", None, "Over all questions. memberOf, the largest relation with 1,542 "
     "test questions per seed, dominates it.", body_size=15)
card(s, 7.3, 4.2, 5.28, 2.25, "Macro average", None, "Each relation's score first, then the mean of the 8. Every relation "
     "counts equally, even derivedFrom with 94 questions. We report both.", body_size=15)

# ============================== 12 · LEAKS ==============================
s = slide(notes="The hard part of splitting is making sure no hidden fact is secretly present in training in another form. "
          "We handled four ways that could happen: reversed facts, inferred copies, duplicate entities, and entities "
          "unseen in training.")
header(s, "Phase 2 · Splitting fairly", "Four ways a hidden answer could leak into training")
lk = [("Reversed facts", "“A hasMember B” = “B memberOf A”. Every fact is turned into one standard direction first."),
      ("Inferred copies", "Rules create extra facts (partnership works both ways). Inferred copies are never training data "
       "and are filtered when scoring."),
      ("Duplicate entities", "The same organisation can appear twice, linked by “same as”. All facts between the same pair "
       "of actors, counting duplicates, stay on one side."),
      ("Unseen entities", "A hidden fact about an entity with no training facts can't be answered. Those facts are moved "
       "back to training.")]
for i, (t, b) in enumerate(lk):
    card(s, L + (i % 2) * 6.0, 1.85 + (i // 2) * 2.4, 5.8, 2.2, f"Risk {i + 1}", t, b, body_size=15)

# ============================== 13 · SPLIT RESULT ==============================
s = slide(notes="We aimed for 80/10/10 and ended near 90/5/5, because about four thousand held-out groups involved an "
          "entity unseen in training and had to move back. Every split was built five times with different seeds, and "
          "for two duplicate rules: full and strict.")
header(s, "Phase 2 · Splitting fairly", "The split we ended with")
bar_chart(s, L, 1.75, 5.8, 4.6, ["Training", "Validation", "Test"], [("Planned", (80, 10, 10)), ("Realised", (90, 5, 5))],
          [C["paper2"], C["accent"]], fmt='0"%"', gap=80, axis_fmt='0"%"')
bullets(s, 7.0, 1.9, 5.6, 4.8, [
    ("~4,000 held-out groups moved back ", "to training because an entity in them appeared nowhere else."),
    ("Test leans to better-connected actors: ", "median smaller-end training degree 6–7 in test vs 2 in training."),
    ("5 seeds (0–4): ", "five independent random splits; every model runs on all five."),
    ("Two duplicate rules: ", "full (also shared outside records such as Wikidata) and strict (direct “same as” links only)."),
    ("Unit of splitting: ", "the unordered pair of duplicate groups, so all facts between two actors move together.")], 16)

# ============================== 14 · FIVE MODELS ==============================
s = slide(notes="Every model learns a vector of 200 numbers per entity and uses it to score answers. Popularity is the floor. "
          "DistMult and TransE are standard embedding models. R-GCN builds vectors from neighbours with relation-specific "
          "weights. The untyped GCN is the same network with relation types switched off.")
header(s, "Phases 3–4 · The models", "Five ways to guess a missing link")
md = [("pop", "Popularity", "No learning. Guesses whoever fills that slot most often in training. The floor."),
      ("distmult", "DistMult", "Entity and relation vectors multiplied together. Handles symmetry; sees facts in isolation."),
      ("transe", "TransE", "A relation is a step in space: head + relation ≈ tail. Handles direction, not symmetry."),
      ("gcn", "GCN (untyped)", "R-GCN with every edge treated alike. Tests whether relation types matter."),
      ("rgcn", "R-GCN", "Builds each vector from its neighbours with weights per relation type; scores with DistMult.")]
for i, (k, t, b) in enumerate(md):
    x = L + i * 2.4
    card(s, x, 1.85, 2.25, 4.6)
    box(s, x + 0.25, 2.1, 0.5, 0.12, C[k], 0.5)
    text(s, x + 0.25, 2.4, 1.9, 0.5, t, 18, font=HEAD)
    text(s, x + 0.25, 3.0, 1.85, 3.3, b, 14, C["soft"], spacing=1.25)

# ============================== 15 · FORMULAS ==============================
s = slide(notes="DistMult multiplies three vectors position by position and sums them; because multiplication doesn't care "
          "about order, it is symmetric. TransE measures how far head plus relation lands from tail. All models are "
          "trained the same way: for each training question, score every entity and push the true one up.")
header(s, "Phases 3–4 · The models", "How the embedding models score a fact")
card(s, L, 1.85, 5.8, 2.6, "DistMult", None, None)
text(s, L + 0.3, 2.45, 5.2, 0.6, "score(h, r, t) = Σᵢ hᵢ · rᵢ · tᵢ", 18, C["accent"], font=MONO)
text(s, L + 0.3, 3.15, 5.2, 1.2, "Symmetric: swapping h and t gives the same score. Good for hasPartner; we query in one "
     "fixed direction for the others.", 14, C["soft"])
card(s, L + 6.03, 1.85, 5.8, 2.6, "TransE (L2)", None, None)
text(s, L + 6.33, 2.45, 5.2, 0.6, "score(h, r, t) = −‖h + r − t‖₂", 18, C["accent"], font=MONO)
text(s, L + 6.33, 3.15, 5.2, 1.2, "Direction-aware, but can't express symmetry (hasPartner MRR 0.048). L1 was dropped: it "
     "needed 21.3 GB per batch.", 14, C["soft"])
card(s, L, 4.65, CW, 1.85, "Shared training recipe (1-N scoring)", None, None)
text(s, L + 0.3, 5.25, CW - 0.6, 1.2, [
    "For each training question, every model scores all 27,945 entities; cross-entropy pushes the true answer to the top. "
    "Adam optimiser, 200-dimensional vectors, early stopping on validation MRR. Same supervision for all: every training "
    "fact, targets and context."], 15, C["soft"])

# ============================== 16 · R-GCN ==============================
s = slide(notes="This is the core idea. Person P has one known link, to think tank T. With one layer, P receives a message "
          "from T over an employedBy edge. With two layers, T's funder and network also reach P. R-GCN keeps the relation "
          "type of each message, so 'my employer is funded by F' differs from 'my employer is a member of N'. The untyped "
          "GCN loses that distinction.")
header(s, "Phases 3–4 · The models", "R-GCN: learn from neighbours, by relation type")
nodes = {"P": (1.1, 3.9, "Person P"), "T": (3.3, 3.9, "Think tank T"), "F": (5.5, 2.4, "Foundation F"),
         "N": (5.5, 5.4, "Network N"), "Q": (1.9, 2.3, "Person Q")}
edges = [("P", "T", "employedBy", "rgcn"), ("T", "F", "fundedBy", "distmult"), ("T", "N", "memberOf", "transe"), ("Q", "T", "employedBy", "rgcn")]
for a, b, rel, col in edges:
    (x1, y1, _), (x2, y2, _) = nodes[a], nodes[b]
    ln = s.shapes.add_connector(1, Inches(x1), Inches(y1), Inches(x2), Inches(y2))
    ln.line.color.rgb = C[col]
    ln.line.width = Pt(3)
    dy = 0.08 if a == "Q" else -0.4
    text(s, (x1 + x2) / 2 - 0.7 + (0.55 if a == "Q" else 0), (y1 + y2) / 2 + dy, 1.4, 0.3, rel, 11, C["soft"], font=MONO, align=PP_ALIGN.CENTER)
for k, (x, y, lab) in nodes.items():
    o = s.shapes.add_shape(MSO_SHAPE.OVAL, Inches(x - 0.22), Inches(y - 0.22), Inches(0.44), Inches(0.44))
    o.fill.solid()
    o.fill.fore_color.rgb = C["accent"] if k == "P" else C["ink"]
    o.line.fill.background()
    text(s, x - 0.9, y + 0.28, 1.8, 0.3, lab, 13, align=PP_ALIGN.CENTER, bold=(k == "P"))
text(s, L, 6.35, 5.6, 0.4, "Invented example: P has a single known fact.", 12, C["soft"])
code(s, 6.75, 1.8, 5.83, 1.0, "h_i' = W_0 h_i + Σ_r Σ_(j∈N_r(i)) (1/|N_r(i)|) W_r h_j", 12)
bullets(s, 6.75, 3.25, 5.83, 3.4, [
    ("Layer 1: ", "P hears from T, through an employedBy-specific weight W_employedBy."),
    ("Layer 2: ", "T's funder, network and colleague now reach P too."),
    ("Basis decomposition: ", "each W_r is a mix of 8 shared matrices, so rare relations still get stable weights."),
    ("Untyped GCN: ", "one shared W for all edges; funding and membership look identical."),
    ("Decoder: ", "the DistMult formula on the new vectors.")], 15)

# ============================== 17 · CODE MAP ==============================
s = slide(notes="The code is about 4,200 lines of Python: ten modules in src, four test files, and Colab notebooks that call "
          "the modules. Each notebook does one phase. The notebooks are written as plain .py files and converted with a "
          "small tool, so the logic lives in tested modules, not in notebook cells.")
header(s, "Code · Architecture", "Ten modules, tested locally, run on Colab")
rows = [["Module (lines)", "Job", "Used by"],
        ["rdf_audit.py (360)", "parse the zip, ontology schema, inference closure, triple accounting", "01"],
        ["extract_graph.py (235)", "entities, duplicate groups, standard directions, evidence, inferred facts", "02"],
        ["split_data.py (105)", "group-level splits, unseen-entity fix, leakage checks", "02"],
        ["lp_data.py (178)", "load a split; checksums, leakage guards, filter sets, candidate masks", "04–07"],
        ["models.py (208)", "Popularity, DistMult, TransE, R-GCN / GCN behind one interface", "04–06b"],
        ["train.py (87)", "one training loop for every learned model", "04–06b"],
        ["evaluate.py (87)", "filtered, type-constrained ranking; MRR and Hits", "all"],
        ["experiments.py (190)", "configs, tuning grids, resumable runs, model selection", "04–06b"],
        ["compare.py (182)", "paired tests, bootstrap, robustness, experiment log", "06, 06b"],
        ["analysis.py (150)", "degree buckets, hard questions, spot checks, top-k", "07"]]
table(s, L, 1.75, 8.3, rows, [2.4, 5.0, 0.9], size=12, row_h=0.42)
card(s, 9.3, 1.75, 3.28, 2.2, "Workflow", None, "Write .py → run tests locally → convert to notebook → Drive → Colab "
     "“Run all” → read results.", body_size=14)
card(s, 9.3, 4.1, 3.28, 2.45, "Stack", None, "Python 3, rdflib, pandas, PyTorch, PyTorch Geometric (RGCNConv), "
     "SciPy. GPU: NVIDIA T4.", body_size=14)

# ============================== 18 · CODE: AUDIT ==============================
s = slide(notes="This function re-derives every inferred fact from the ontology's rules: inverses, symmetry and parent "
          "relations. It repeats until nothing new appears, called a fixpoint. We used it twice: to prove every inferred "
          "triple in LACK is explained, and later to check that no held-out fact can be derived from training facts.")
header(s, "Code · rdf_audit.py", "Re-deriving the inferred facts ourselves")
code(s, L, 1.75, 7.4, 4.75, '''def closure(facts: set, schema: dict) -> set:
    """Forward-chain inverse, symmetric and subPropertyOf
    rules to a fixpoint."""
    inv, sup = schema["inverse"], schema["all_supers"]
    out, frontier = set(facts), set(facts)
    while frontier:
        new = set()
        for s, p, o in frontier:
            for q in inv.get(p, ()):
                t = (o, q, s)          # inverse / symmetric
                if t not in out:
                    new.add(t)
            for q in sup.get(p, ()):
                t = (s, q, o)          # parent relation
                if t not in out:
                    new.add(t)
        out |= new
        frontier = new
    return out''', 13)
bullets(s, 8.45, 1.85, 4.13, 4.7, [
    ("Input: ", "a set of (subject, predicate, object) triples."),
    ("Each round ", "adds inverse facts and parent-relation facts not yet seen."),
    ("Stops ", "when a round adds nothing (fixpoint)."),
    ("Result: ", "all 124,029 inferred LACK facts are reproduced; none are missing."),
    ("Reused ", "in the leakage check: closure(train) ∩ held-out must be empty.")], 15)

# ============================== 19 · CODE: SPLIT ==============================
s = slide(notes="Groups are the unit of splitting. Each group is labelled by its rarest target relation so every relation "
          "is split in proportion. Groups are shuffled with the seed and assigned by cumulative size. Then a loop moves "
          "back to training any held-out group that mentions an entity with no training fact, until none are left.")
header(s, "Code · split_data.py", "Group-level, stratified splits with an unseen-entity fix")
code(s, L, 1.75, CW, 3.85, '''stratum = t2.groupby(group_col, sort=True).relation.first()   # rarest target relation per group
rng = np.random.default_rng(seed)
for s in sorted(stratum.unique()):
    gs = np.array(sorted(stratum.index[stratum == s])); rng.shuffle(gs)
    sizes = n_target.loc[gs].to_numpy(dtype=float)
    mid = (np.cumsum(sizes) - sizes / 2) / sizes.sum()             # group's position in the shuffled order
    for gid, m in zip(gs, mid):
        split_of[gid] = "train" if m < ratios[0] else ("valid" if m < ratios[0] + ratios[1] else "test")
split = e[group_col].map(split_of).fillna("train").to_numpy(dtype=object)  # context-only groups -> train
while True:                                                        # unseen-entity fixpoint
    tr = split == "train"
    seen = set(e.head_id[tr]) | set(e.tail_id[tr])
    bad_mask = (~tr) & e.is_target.to_numpy() & ~(e.head_id.isin(seen) & e.tail_id.isin(seen)).to_numpy()
    bad = set(e[group_col][bad_mask])
    if not bad:
        break
    split[e[group_col].isin(bad).to_numpy()] = "train"''', 12)
card(s, L, 5.78, 3.85, 0.9, None, None, None)
text(s, L + 0.25, 5.9, 3.4, 0.7, "Groups, not facts, are split: all facts between two actors move together.", 13, C["soft"])
card(s, L + 4.0, 5.78, 3.85, 0.9, None, None, None)
text(s, L + 4.25, 5.9, 3.4, 0.7, "Stratified by rarest relation, so small relations keep their share.", 13, C["soft"])
card(s, L + 8.0, 5.78, 3.83, 0.9, None, None, None)
text(s, L + 8.25, 5.9, 3.4, 0.7, "The loop is why we got 90/5/5 instead of 80/10/10.", 13, C["soft"])

# ============================== 20 · CODE: GUARDS ==============================
s = slide(notes="Every time any model loads a split, this code re-checks the files and the leakage rules. If a file's "
          "fingerprint differs from the manifest written in phase 2, or a held-out pair appears in training, the run stops "
          "with an error. It also builds the set of all known true facts used for filtered ranking, and the candidate masks.")
header(s, "Code · lp_data.py", "Leakage guards that run before every single experiment")
code(s, L, 1.75, CW, 4.05, '''for rel in files:                                   # inputs must match the Phase-2 manifest
    assert _sha(f"{project}/{rel}") == prep["outputs"][rel]["sha256"], f"checksum mismatch: {rel}"

# --- leakage guards (re-checked here so every model run asserts them) ---
held_groups = set(e[e.split != "train"][group_col])
assert not (set(tr[group_col]) & held_groups), "held-out group present in training"
pairs = lambda a: {(min(h, t), max(h, t)) for h, _, t in a}
assert not (pairs(train_all) & (pairs(valid) | pairs(test))), "held-out entity pair in training"

# --- filter set: all asserted + canonical inferred (+ symmetric reversals) ---
known = set(map(tuple, e[["head_id", "rel_id", "tail_id"]].to_numpy()))
known |= {(iri2id[h], rel2id[r], iri2id[t]) for h, r, t in inf.itertuples(index=False)
          if h in iri2id and t in iri2id}
known |= {(t, r, h) for h, r, t in list(known) if r in sym}
# --- candidates: entity types seen in that slot during training (>= 1% share) ---
mask[r] = seen & (np.isin(etype, list(ok)) | (etype == 2))''', 12)
bullets(s, L, 5.95, CW, 0.8, [("Fail loudly: ", "a wrong file or a leak stops the run; it can't silently produce a number.")], 15)

# ============================== 21 · CODE: R-GCN ==============================
s = slide(notes="The message graph is built from training facts only, with a separate type for each reverse direction. "
          "Before each training step, prepare_step removes the edges of the facts in the batch, and their whole duplicate "
          "group, so the model never sees the answer it is being asked for. Then the encoder runs and DistMult scores.")
header(s, "Code · models.py", "R-GCN: build the graph, hide the batch's facts")
code(s, L, 1.7, CW, 4.7, '''def set_graph(self, data, device):                       # training facts only
    h, r, t = tr[:, 0], tr[:, 1], tr[:, 2]
    self.edge_index = torch.cat([torch.stack([h, t]), torch.stack([t, h])], 1)
    self.edge_type = torch.cat([r, r + self.n_rel]) if self.typed else torch.zeros(2 * len(tr), ...)
    self.edge_group = torch.cat([g, g])                      # duplicate-group id of each edge
def encode(self, keep=None):
    ei, et = (self.edge_index, self.edge_type) if keep is None else (self.edge_index[:, keep], self.edge_type[keep])
    x = self.E.weight + self.T(self.etype)                   # entity + type (person / organisation)
    for i, conv in enumerate(self.convs):                    # RGCNConv(dim, dim, 2R types, num_bases=8)
        x = conv(self.drop(x), ei, et)
        if i < len(self.convs) - 1:
            x = F.relu(x)
    return x
def prepare_step(self, batch_groups):                        # before every training step
    keep = ~torch.isin(self.edge_group, batch_groups)        # hide the batch's own facts
    self.X = self.encode(keep)
def score(self, direction, q_ent, rel):                      # DistMult decoder on encoded vectors
    return self.drop(self.X[q_ent] * self.R(rel)) @ self.X.t()''', 11)
text(s, L, 6.5, CW, 0.6, "Simplified excerpt. typed=False gives the untyped GCN: same code, one edge type.", 13, C["soft"])

# ============================== 22 · CODE: TRAIN ==============================
s = slide(notes="One loop trains every learned model. Each epoch shuffles tail and head questions into batches. For each "
          "batch the model scores all entities and cross-entropy pushes the true answer up. Every five epochs we measure "
          "validation MRR, keep the best weights, and stop after four checks without improvement.")
header(s, "Code · train.py", "One training loop for every model")
code(s, L, 1.75, 8.0, 4.85, '''for ep in range(1, max_ep + 1):
    batches = []                        # tail and head questions
    for name, Q in (("tail", tail), ("head", head)):
        perm = rng.permutation(len(Q["q"]))
        batches += [(name, perm[i:i + bs]) for i in ...]
    for bi in rng.permutation(len(batches)):
        direction, idx = batches[bi]
        model.prepare_step(groups_of(idx))   # R-GCN only
        scores = model.score(direction, q, r) # [batch, 27,945]
        loss = F.cross_entropy(scores, a) + model.reg(q, r, a)
        opt.zero_grad(); loss.backward()
        clip_grad_norm_(model.parameters(), cfg["clip"])
        opt.step()
    if ep % cfg["eval_every"] == 0:      # early stopping
        mrr = ev.metrics(ev.rank(model, data, data.valid, device))["micro"]["MRR"]
        if mrr > best + 1e-4: best, best_state, bad = mrr, copy(weights), 0
        else:
            bad += 1
            if bad >= cfg["patience"]: break
model.load_state_dict(best_state)       # best epoch, not last''', 12)
bullets(s, 9.0, 1.85, 3.58, 4.7, [
    ("1-N scoring: ", "every entity is a candidate in every step."),
    ("Same loop ", "for DistMult, TransE, GCN and R-GCN."),
    ("Validation only ", "decides when to stop; test is untouched."),
    ("Seeded: ", "torch and numpy seeds fixed per run.")], 15)

# ============================== 23 · CODE: EVALUATE ==============================
s = slide(notes="Evaluation is shared by every model. For each question we take the score row, remove candidates of the wrong "
          "type, remove other known true answers, put the true answer back, and count how many score higher and how many "
          "tie. Ties count half. A built-in check asserts that no known answer survived filtering.")
header(s, "Code · evaluate.py", "Filtered ranking with ties counted half")
code(s, L, 1.75, CW, 3.6, '''scores = model.score(direction, qt, rt).float()      # one row per question, all entities
true_s = scores[ar, at].clone()                      # score of the true answer
sc = scores.clone()
sc[~(ct[rt] if direction == "tail" else ch[rt])] = -float("inf")   # wrong entity type for this slot
sc[rows, other_known_answers] = -float("inf")        # filtered setting
sc[ar, at] = true_s                                  # put the true answer back
greater = (sc > true_s[:, None]).sum(1)
equal = (sc == true_s[:, None]).sum(1) - 1           # ties, not counting itself
rk = 1 + greater.double() + equal.double() / 2       # ties count half
if check_filter:
    assert not torch.isfinite(sc[i, others]).any(), "a known positive survived filtering"''', 12.5)
card(s, L, 5.55, 3.85, 1.1, None, None, None)
text(s, L + 0.25, 5.68, 3.4, 0.9, "MRR = mean(1 / rank);  Hits@k = share with rank ≤ k.", 14, C["soft"])
card(s, L + 4.0, 5.55, 3.85, 1.1, None, None, None)
text(s, L + 4.25, 5.68, 3.4, 0.9, "Micro over all questions; macro over the 8 relations.", 14, C["soft"])
card(s, L + 8.0, 5.55, 3.83, 1.1, None, None, None)
text(s, L + 8.25, 5.68, 3.4, 0.9, "Tested: constant scores give rank ≈ (n+1)/2, never 1.", 14, C["soft"])

# ============================== 24 · CODE: RUNNER ==============================
s = slide(notes="Every run is identified by model, phase, a hash of its settings, seed and split variant. If its record "
          "already exists it is skipped, which made Colab disconnects harmless. Test metrics are computed only in final "
          "runs. Records are written atomically, and failures are logged before re-raising.")
header(s, "Code · experiments.py", "Resumable, reproducible runs and a fixed protocol")
code(s, L, 1.75, 7.6, 4.3, '''rid = f"{name}__{phase}__{cfg_id(cfg)}__seed{seed}_{variant}"
if os.path.exists(path):              # resume after a disconnect
    return json.load(open(path))
model = models.build(name, data, cfg, device)
stats, hist = train.fit(model, data, cfg, device, seed=seed)
v = ev.rank(model, data, data.valid, device, check_filter=True)
if phase.endswith("final"):           # test only in final runs
    t = ev.rank(model, data, data.test, device, check_filter=True)
    save ranks + checkpoint
json.dump(rec, open(tmp, "w"))
os.replace(tmp, path)                 # atomic write
# on any exception: append to runs_failed.jsonl, re-raise''', 12.5)
rows = [["Model", "Tuning grid (seed 0, validation)"], ["DistMult", "lr {1e-3, 3e-3} × dropout {0, 0.3} × N3 {0, 1e-3}"],
        ["TransE", "lr {1e-3, 3e-3} × dropout {0, 0.3}, L2"], ["R-GCN", "lr {1e-3, 3e-3} × dropout {0.2, 0.4} × layers {1, 2}"],
        ["GCN", "R-GCN's chosen setting, not tuned"]]
table(s, 8.55, 1.75, 4.03, rows, [1.05, 2.98], size=11, row_h=0.62)
text(s, 8.55, 5.0, 4.03, 1.5, "Selection: best validation micro-MRR (macro breaks ties). Then seeds 0–4, and only then the "
     "test set.", 14, C["soft"])

# ============================== 25 · CODE: TESTS ==============================
s = slide(notes="Four local test suites run on a synthetic graph built to look like LACK, so the whole pipeline is checked "
          "before any GPU time is spent. On top of that, every notebook asserts versions, checksums, leakage rules and "
          "an overfit sanity check before real training.")
header(s, "Code · Testing", "How we know the code does what we claim")
rows = [["Test file", "What it checks"],
        ["test_rdf_audit.py", "closure and triple accounting on a tiny hand-made ontology"],
        ["test_extract_split.py", "duplicate groups, standard directions; splits pass every leakage check"],
        ["test_phase4.py", "5 models train end to end; resume works; ties count half; overfit reaches MRR 1.0; TransE L2 = cdist"],
        ["test_compare.py", "bootstrap point = run-record difference; Holm correction; paired tests"]]
table(s, L, 1.75, 7.6, rows, [2.2, 5.4], size=12, row_h=0.62)
card(s, 8.55, 1.75, 4.03, 4.8, "Checks inside every notebook", None, [
    "• source versions asserted (no stale code)",
    "• input checksums vs manifest",
    "• leakage guards on load",
    "• no held-out pair in R-GCN's graph",
    "• memorise 300 facts before real runs",
    "• no known answer survives filtering"], body_size=14)
text(s, L, 5.15, 7.6, 1.4, "The tests caught real bugs before they reached results: inferred facts double-counted, and "
     "a duplicate count inflated by external links.", 14, C["soft"])

# ============================== 26 · RESULTS MAIN ==============================
s = slide(notes="Test MRR, averaged over five seeds. R-GCN is best at 0.123, then DistMult 0.112, the untyped GCN 0.110, "
          "TransE 0.101, and popularity 0.047. R-GCN also leads on Hits@3 and Hits@10, but ties DistMult on Hits@1: its "
          "gain comes from moving answers into the top ten, not sharper first guesses. It costs about twice the training "
          "time and five times the GPU memory.")
header(s, "Phase 4 · Results", "Main results on the test set (mean over 5 seeds)")
mrr = {"popularity": .0472, "transe": .1010, "distmult": .1118, "gcn": .1098, "rgcn": .1228}
bar_chart(s, L, 1.7, 5.4, 4.9, [n for _, n in MODELS], [("Test MRR (micro)", [mrr[k] for k, _ in MODELS])],
          [C[k] for k, _ in MODELS], per_point=True, legend=False, maxv=0.14, gap=50)
rows = [["Model", "MRR", "± std", "macro", "H@1", "H@10", "Train", "GPU"],
        ["Popularity", "0.047", "0.002", "0.050", "0.018", "0.102", "–", "–"],
        ["TransE", "0.101", "0.002", "0.094", "0.036", "0.237", "3.6 min", "0.7 GB"],
        ["DistMult", "0.112", "0.006", "0.099", "0.062", "0.214", "4.8 min", "0.5 GB"],
        ["GCN (untyped)", "0.110", "0.004", "0.104", "0.053", "0.224", "2.4 min", "2.0 GB"],
        ["R-GCN", "0.123", "0.003", "0.117", "0.063", "0.244", "9.8 min", "3.0 GB"]]
table(s, 6.4, 1.8, 6.18, rows, [1.45, 0.68, 0.62, 0.68, 0.62, 0.68, 0.75, 0.7], size=12, row_h=0.5, hl_row=5)
text(s, 6.4, 5.05, 6.18, 1.6, "R-GCN leads on MRR (micro and macro), Hits@3 and Hits@10, but not Hits@1. It moves answers "
     "into the top 10 rather than sharpening the first guess.", 14, C["soft"])

# ============================== 27 · RELATIONS ==============================
s = slide(notes="Relation by relation, R-GCN is best on five of eight. DistMult wins memberOf, the largest relation, and "
          "TransE wins leadsAt and employedBy. On sponsored, popularity beats the two embedding baselines because a few "
          "sponsors dominate, and only the graph models get past that. TransE struggles on hasPartner because it is symmetric.")
header(s, "Phase 4 · Results", "Test MRR relation by relation (best in bold)")
per = {"memberOf": [.0327, .1159, .1486, .1243, .1409], "contributedTo": [.0425, .0753, .0807, .0781, .0935],
       "fundedBy": [.0950, .1369, .1130, .1483, .1518], "leadsAt": [.0229, .1141, .0988, .0915, .1010],
       "employedBy": [.0180, .0789, .0623, .0656, .0700], "sponsored": [.1119, .0870, .0828, .1270, .1300],
       "hasPartner": [.0435, .0480, .1252, .1123, .1439], "derivedFrom": [.0339, .0939, .0773, .0836, .1028]}
qps = {"memberOf": 1542, "contributedTo": 742, "fundedBy": 512, "leadsAt": 402, "employedBy": 368, "sponsored": 324, "hasPartner": 296, "derivedFrom": 94}
rows = [["Relation", "Questions", "Popularity", "TransE", "DistMult", "GCN", "R-GCN"]]
bold = set()
for i, (rel, vals) in enumerate(per.items(), 1):
    rows.append([rel, f"{qps[rel]:,}"] + [f"{v:.3f}" for v in vals])
    bold.add((i, 2 + vals.index(max(vals))))
table(s, L, 1.75, 7.9, rows, [1.75, 1.15, 1.1, 0.95, 1.05, 0.9, 1.0], size=13, row_h=0.47, bold_cells=bold)
bullets(s, 8.95, 1.85, 3.63, 4.7, [
    ("R-GCN best on 5 of 8: ", "contributedTo, fundedBy, sponsored, hasPartner, derivedFrom."),
    ("DistMult wins memberOf, ", "the largest relation."),
    ("TransE wins ", "leadsAt and employedBy."),
    ("sponsored: ", "popularity beats both embedding baselines."),
    ("hasPartner: ", "TransE fails on symmetry (0.048).")], 14)

# ============================== 28 · STATS ==============================
s = slide(notes="To check the win is not luck, we compared models seed by seed on identical splits. R-GCN beat DistMult on "
          "every seed, by 0.007 to 0.016; the paired t-test gives p = 0.002. Resampling test questions gives a 95 percent "
          "range of plus 0.0075 to plus 0.0143, which excludes zero. Against the untyped GCN, R-GCN also wins every seed.")
header(s, "Phase 5 · Statistics", "Is the lead real? Seed by seed, on identical splits")
bar_chart(s, L, 1.7, 6.2, 4.6, ["Seed 0", "Seed 1", "Seed 2", "Seed 3", "Seed 4"],
          [("R-GCN − DistMult", (.00684, .00919, .011, .01123, .0163)), ("R-GCN − untyped GCN", (.0115, .01351, .01152, .01299, .01544))],
          [C["distmult"], C["gcn"]], fmt="0.000", maxv=0.02, gap=70, axis_fmt="0.000")
rows = [["Comparison", "Diff.", "Won", "p"], ["R-GCN vs DistMult (primary)", "+0.011", "5/5", "0.002"],
        ["R-GCN vs GCN (secondary)", "+0.013", "5/5", "0.0001"], ["GCN vs DistMult", "−0.002", "1/5", "0.12"],
        ["R-GCN vs DistMult, Hits@1", "+0.000", "2/5", "0.89"], ["R-GCN vs DistMult, Hits@10", "+0.030", "5/5", "0.001"]]
table(s, 7.2, 1.8, 5.38, rows, [2.9, 0.85, 0.7, 0.93], size=12, row_h=0.48)
text(s, 7.2, 4.85, 5.38, 1.8, "Bootstrap over test questions: R-GCN − DistMult = +0.0109, 95% range +0.0075 to +0.0143. "
     "Holm correction over the two pre-registered tests keeps both significant.", 14, C["soft"])

# ============================== 29 · ROBUST ==============================
s = slide(notes="We re-ran everything with the same chosen settings on the strict split, which changes which facts are "
          "hidden. The order barely moves. R-GCN still beats DistMult on all five seeds. Its lead over the untyped GCN "
          "shrinks to 0.0085 but stays just significant.")
header(s, "Phase 5 · Robustness", "Same result on the stricter split")
bar_chart(s, L, 1.7, 7.3, 4.85, [n for _, n in MODELS],
          [("Full split", (.0472, .1010, .1118, .1098, .1228)), ("Strict split", (.0460, .0989, .1073, .1106, .1191))],
          [C["accentL"], C["accent"]], maxv=0.14, gap=60)
bullets(s, 8.35, 1.9, 4.23, 4.7, [
    ("Strict split: ", "only direct “same as” links count as duplicates."),
    ("Not re-tuned: ", "each model keeps its chosen settings."),
    ("R-GCN vs DistMult: ", "+0.0118, 5/5 seeds, p = 0.018, range +0.0085 to +0.0150."),
    ("R-GCN vs GCN: ", "+0.0085, 5/5 seeds, p = 0.047.")], 15)

# ============================== 30 · PROBLEMS ==============================
s = slide(notes="Six problems came up and each was fixed and documented. The two that changed the protocol, the platform "
          "switch and dropping TransE L1, are reported as deviations. The R-GCN sanity-check failure was a flaw in the "
          "check, confirmed with a controlled test before changing it.")
header(s, "Process", "Problems we hit, and how each was fixed")
pr = [("Platform", "Kaggle had no internet without phone verification; moved to Colab + Drive. Reported as a deviation."),
      ("Duplicate count", "External links were treated as internal duplicates (98%). Fixed to LACK-only groups."),
      ("Inferred facts", "Documented facts were not subtracted from inferred ones. Fixed before any model ran."),
      ("TransE memory", "L1 needed 21.3 GB per batch on a 15 GB GPU. Kept exact L2; 4 settings instead of 8."),
      ("R-GCN check", "Trained without each fact's edge, tested with it: 0.35 vs 0.98 the fair way. Check rewritten."),
      ("GPU quota", "Colab's free allowance ran out once. Saved runs meant nothing was lost.")]
for i, (t, b) in enumerate(pr):
    card(s, L + (i % 3) * 4.0, 1.85 + (i // 3) * 2.4, 3.8, 2.2, None, t, b, body_size=14)

# ============================== 31 · LIMITS ==============================
s = slide(notes="These results have limits. The task is hard in absolute terms. Tuning stopped at the edge of every range. "
          "The test set favours well-connected actors. And LACK is a watchdog record, not the world: a missing link is "
          "not false, and a link is not proof of influence.")
header(s, "Limitations", "What these results do not show")
lm = [("Hard in absolute terms", "The best model ranks the right answer first only about 6% of the time."),
      ("Tuning at the edge", "Every chosen setting is at the end of its range; R-GCN's dropout 0.4 beat 0.2 every time."),
      ("Biased test set", "Facts about isolated actors stayed in training, so results favour well-connected actors."),
      ("LACK is not the world", "It records what three watchdogs documented. A missing link isn't false; a link isn't proof."),
      ("Run-to-run noise", "GPU arithmetic varies slightly, hence averages over 5 seeds."),
      ("Licence", "Treated as CC BY-NC 4.0 until the authors clarify the discrepancy.")]
for i, (t, b) in enumerate(lm):
    card(s, L + (i % 2) * 6.0, 1.8 + (i // 2) * 1.65, 5.8, 1.5, None, t, b, body_size=14, title_size=18)

# ============================== 32 · NEXT ==============================
s = slide(notes="Phase six is ready: where R-GCN helps by connectedness, questions every model fails, and real examples "
          "checked against their source pages. An optional exploratory tuning run tests the edge-of-range concern. The most "
          "useful next step is to ask R-GCN about links not in LACK and have a person verify a sample.")
header(s, "Next steps", "What comes next")
nx = [("Phase 6 · ready", "Where it helps", "Accuracy by connectedness, questions every model fails, spot checks with source pages."),
      ("Optional · ready", "Exploratory tuning", "Higher dropout and learning rates for R-GCN and DistMult, reported separately."),
      ("Report", "Write it up", "Methods, results, limitations, deviations, licence and attribution."),
      ("Usefulness", "Real leads", "Ask R-GCN about links not in LACK; a person checks ~50 against public sources.")]
for i, (tg, t, b) in enumerate(nx):
    card(s, L + i * 3.0, 1.85, 2.85, 4.6, tg, t, b, body_size=15)

# ============================== 33 · Q&A 1 ==============================
s = slide(notes="Likely questions from a reviewer, with short answers you can give.")
header(s, "Likely questions", "Questions you may be asked (1/2)")
qa = [("How do you prevent leakage?", "Group-level splits by actor pair, merged inverses, inferred facts excluded, asserts "
       "on every load, and the batch's facts hidden from R-GCN's graph."),
      ("Why filtered ranking?", "Standard since Bordes et al. (2013): other true answers must not count as mistakes."),
      ("Why 1-N cross-entropy?", "It scores every entity each step; a strong, standard setup, identical for all models."),
      ("Is +0.011 meaningful?", "About 10% relative; 5/5 seeds; p = 0.002; 95% range excludes zero; holds on strict.")]
for i, (q, a) in enumerate(qa):
    card(s, L + (i % 2) * 6.0, 1.8 + (i // 2) * 2.45, 5.8, 2.25, None, q, a, body_size=14, title_size=18)

# ============================== 34 · Q&A 2 ==============================
s = slide(notes="More likely questions. On memberOf, the explanation is a hypothesis to test in phase six, not a finding.")
header(s, "Likely questions", "Questions you may be asked (2/2)")
qa = [("Why does R-GCN lose on memberOf?", "Not yet known. One hypothesis: neighbour averaging blurs hub-heavy memberships "
       "that free embeddings memorise. Phase 6 tests it."),
      ("Why tune on seed 0 only?", "Compute budget; fixed in advance and identical for every model. Test never used."),
      ("Why not new entities (inductive)?", "Embedding models can't score unseen entities; we report the transductive setting."),
      ("Is it reproducible?", "Fixed seeds, input checksums, source versions in every run record, saved ranks and checkpoints.")]
for i, (q, a) in enumerate(qa):
    card(s, L + (i % 2) * 6.0, 1.8 + (i // 2) * 2.45, 5.8, 2.25, None, q, a, body_size=14, title_size=18)

# ============================== 35 · CLOSING ==============================
s = slide(True, "To close: R-GCN predicts held-out LACK relationships modestly but reliably better than the best baseline, "
          "and the benefit comes from relation types. Next, find out where it helps and whether its new suggestions hold up.")
text(s, L, 1.6, CW, 0.4, "IN ONE SENTENCE", 13, C["accentL"], font=MONO, bold=True)
text(s, L, 2.1, 11.5, 2.6, "Using relation types in a graph neural network finds missing lobbying links about 10% better "
     "than the best standard model, and the gain survives every check we ran.", 34, font=HEAD, spacing=1.1)
text(s, L, 5.2, 11.5, 1.2, "Data: LACK Knowledge Graph v1.1, ClimateSense project (climatesense-project.eu/lack), "
     "CC BY-NC 4.0, with attribution.", 14, C["dsoft"])

os.makedirs(os.path.dirname(OUT), exist_ok=True)
prs.save(OUT)
print("saved", os.path.abspath(OUT), "slides:", len(prs.slides))
