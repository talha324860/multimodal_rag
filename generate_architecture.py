import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np

# ── canvas ─────────────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(14, 22))
fig.patch.set_facecolor("#0D1117")
ax.set_facecolor("#0D1117")
ax.set_xlim(0, 14)
ax.set_ylim(0, 22)
ax.axis("off")

# ── palette ────────────────────────────────────────────────────────────────
COLS = {
    "input":   ("#C0392B", "#E74C3C"),
    "parse":   ("#1A5276", "#2980B9"),
    "chunk":   ("#6C3483", "#8E44AD"),
    "summ":    ("#1E8449", "#27AE60"),
    "index":   ("#117A65", "#1ABC9C"),
    "fusion":  ("#B7770D", "#F39C12"),
    "rerank":  ("#943126", "#C0392B"),
    "gen":     ("#6C3483", "#9B59B6"),
    "eval":    ("#0E6655", "#17A589"),
}

TEXT_MAIN  = "#E6EDF3"
TEXT_SUB   = "#8B949E"
ARROW_COL  = "#30363D"
BADGE_BG   = "#161B22"
BORDER_COL = "#30363D"

# ── helpers ────────────────────────────────────────────────────────────────
def gradient_box(ax, x, y, w, h, color_dark, color_light, radius=0.35):
    box = FancyBboxPatch(
        (x, y), w, h,
        boxstyle=f"round,pad=0,rounding_size={radius}",
        linewidth=1.6,
        edgecolor=color_light,
        facecolor=color_dark,
        zorder=3,
    )
    ax.add_patch(box)
    highlight = FancyBboxPatch(
        (x + 0.08, y + h * 0.55), w - 0.16, h * 0.38,
        boxstyle=f"round,pad=0,rounding_size={radius * 0.5}",
        linewidth=0,
        facecolor=color_light,
        alpha=0.14,
        zorder=4,
    )
    ax.add_patch(highlight)

def label_circle(ax, cx, cy, r, bg_color, text, fontsize=7):
    circle = plt.Circle((cx, cy), r, color=bg_color, zorder=5)
    ax.add_patch(circle)
    ax.text(cx, cy, text, ha="center", va="center",
            fontsize=fontsize, zorder=6, color="white",
            fontweight="bold", fontfamily="monospace")

def badge(ax, x, y, text, bg="#21262D", fg="#8B949E", fontsize=7.2):
    ax.text(x, y, text, ha="center", va="center",
            fontsize=fontsize, color=fg, zorder=7,
            bbox=dict(boxstyle="round,pad=0.3", facecolor=bg,
                      edgecolor=BORDER_COL, linewidth=0.8))

def arrow(ax, x, y_top, y_bot):
    ax.annotate("",
        xy=(x, y_bot + 0.06), xytext=(x, y_top - 0.06),
        arrowprops=dict(
            arrowstyle="-|>",
            color=ARROW_COL,
            lw=2.2,
            mutation_scale=16,
        ),
        zorder=2,
    )

# ── title ──────────────────────────────────────────────────────────────────
ax.text(7, 21.35, "Multimodal RAG Pipeline",
        ha="center", va="center", fontsize=22, fontweight="bold",
        color=TEXT_MAIN, zorder=6)
ax.text(7, 20.88,
        "PDF  ->  Parse  ->  Chunk  ->  Summarize  ->  Index  ->  Retrieve  ->  Rerank  ->  Generate",
        ha="center", va="center", fontsize=8.5, color=TEXT_SUB, zorder=6)

# ── stage data ─────────────────────────────────────────────────────────────
BOX_W = 9.8
BOX_H = 1.35
BX    = (14 - BOX_W) / 2   # 2.1

stages = [
    # cy      col_key    label    title                      sub1                                        sub2                              badges
    (20.1, "input",  "PDF",    "Input Document",          "attention-is-all-you-need.pdf",             "187 raw elements extracted",     ["PDF"]),
    (18.2, "parse",  "PARSE",  "Document Parsing",        "unstructured  +  hi-res strategy",          "Text / Tables / Images / Formulas / Captions",  ["layout-det", "img-extract"]),
    (16.3, "chunk",  "CHUNK",  "Smart Chunking",          "chunk_by_title  (max 3 000 chars)",         "orphan-table merge  ->  28 final chunks",        ["max=3000", "new@2400"]),
    (14.4, "summ",   "LLM",    "Multimodal Summarization","Groq  Llama-4-Scout-17B",                   "Text context  +  HTML tables  +  base64 images", ["search-opt", "500 tok"]),
    (12.5, "index",  "INDEX",  "Embedding & Indexing",    "Cohere embed-english-v3.0  (1 024-dim)",    "Qdrant cosine distance  +  BM25Okapi sparse",    ["1024-d", "cosine"]),
    (10.6, "fusion", "FUSION", "RAG Fusion",              "5 query variants via Groq Llama-4-Scout",   "EnsembleRetriever  +  Reciprocal Rank Fusion",   ["BM25 50%", "Vec 50%"]),
    (8.7,  "rerank", "RANK",   "Reranking",               "Cohere  rerank-english-v3.0",               "top-5 results  /  relevance threshold 0.5",      ["top-5", "thr>=0.5"]),
    (6.8,  "gen",    "GEN",    "Answer Generation",       "Groq  Llama-4-Scout  (multimodal)",         "raw text + tables + images + chat rewrite",      ["800 tok", "t=0.2"]),
    (4.9,  "eval",   "EVAL",   "RAGAS Evaluation",        "Faithfulness 0.85  /  Precision 1.00",      "Recall 1.00  /  Answer Relevancy 0.78",          ["10 Qs", "llm-judge"]),
]

for i, (cy, ckey, label, title, sub1, sub2, badges) in enumerate(stages):
    dark, light = COLS[ckey]
    top = cy + BOX_H / 2
    bot = cy - BOX_H / 2

    gradient_box(ax, BX, bot, BOX_W, BOX_H, dark, light)

    # numbered circle
    label_circle(ax, BX + 0.70, cy + 0.10, 0.36, light + "99", label, fontsize=6.2)
    ax.text(BX + 0.70, cy - 0.48, f"0{i+1}",
            ha="center", va="center", fontsize=6.5, color=light,
            fontweight="bold", zorder=7)

    # stage title
    ax.text(BX + 1.45, cy + 0.32, title,
            ha="left", va="center", fontsize=12.5, fontweight="bold",
            color=TEXT_MAIN, zorder=7)
    # sub lines
    ax.text(BX + 1.45, cy - 0.02, sub1,
            ha="left", va="center", fontsize=8.3, color=TEXT_SUB, zorder=7)
    ax.text(BX + 1.45, cy - 0.36, sub2,
            ha="left", va="center", fontsize=7.8, color="#6E7681", zorder=7,
            style="italic")

    # badges right side
    bx_start = BX + BOX_W - 0.20
    for j, btxt in enumerate(reversed(badges)):
        badge(ax, bx_start - j * 1.52, cy + 0.32, btxt, fontsize=7.0)

    # arrow to next stage
    if i < len(stages) - 1:
        next_top = stages[i + 1][0] + BOX_H / 2
        arrow(ax, 7.0, bot, next_top)

# ── RAGAS score bars ────────────────────────────────────────────────────────
bar_y = 3.3
ax.text(7, bar_y + 0.52, "RAGAS  Evaluation  Results",
        ha="center", va="center", fontsize=10.5, fontweight="bold",
        color=TEXT_MAIN, zorder=6)

metrics = [
    ("Faithfulness",     0.85, "#27AE60"),
    ("Ctx Precision",    1.00, "#17A2B8"),
    ("Ctx Recall",       1.00, "#F39C12"),
    ("Answer Relevancy", 0.78, "#8E44AD"),
]
bar_total_w = 9.4
bar_h       = 0.22
bar_left    = (14 - bar_total_w) / 2
slot_w      = bar_total_w / len(metrics)

for k, (label, score, color) in enumerate(metrics):
    sx = bar_left + k * slot_w
    # track
    ax.add_patch(FancyBboxPatch(
        (sx + 0.12, bar_y - 0.06), slot_w - 0.24, bar_h,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor=BADGE_BG, edgecolor=BORDER_COL, linewidth=0.8, zorder=3))
    # fill
    fill_w = (slot_w - 0.24) * score
    ax.add_patch(FancyBboxPatch(
        (sx + 0.12, bar_y - 0.06), fill_w, bar_h,
        boxstyle="round,pad=0,rounding_size=0.08",
        facecolor=color, edgecolor="none", linewidth=0, zorder=4))
    # score value
    ax.text(sx + slot_w / 2, bar_y + 0.07, f"{score:.2f}",
            ha="center", va="center", fontsize=8.2, fontweight="bold",
            color="white", zorder=6)
    # label
    ax.text(sx + slot_w / 2, bar_y - 0.38, label,
            ha="center", va="center", fontsize=7.5, color=TEXT_SUB, zorder=6)

# ── footer ─────────────────────────────────────────────────────────────────
ax.text(7, 0.52,
        "Groq  |  Cohere  |  Qdrant  |  LangChain  |  unstructured  |  RAGAS",
        ha="center", va="center", fontsize=8.2, color="#484F58", zorder=6)

# ── save ───────────────────────────────────────────────────────────────────
out = r"c:\Users\muham\Desktop\git_projects\multimodal_rag_project\assets\pipeline.png"
fig.savefig(out, dpi=160, bbox_inches="tight",
            facecolor=fig.get_facecolor())
plt.close(fig)
print("Saved ->", out)
