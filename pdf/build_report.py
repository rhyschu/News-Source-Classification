"""Rebuild the five-page report with Python, ReportLab and Matplotlib.

The report cites local experiment results and a Dec. 4 public benchmark snapshot.
Fill the team details and confirmed publication results below before submission.
"""
from io import BytesIO
from pathlib import Path

from matplotlib.figure import Figure
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle,
)

OUT = Path(__file__).resolve().parent
TEAM = "Tianchen Chu, Jason Yang, and Chen Chen"
CONTRIBUTIONS = (
    "<b>Tianchen Chu</b> — early phase, data collection and preparation, including the publisher sitemap workflow and split review. "
    "<b>Jason Yang</b> — middle phase, baseline and model comparisons, including validation and accuracy reporting. "
    "<b>Chen Chen</b> — final phase, mixture model training and tuning, data-source analysis, and report preparation. "
    "<i>Working allocation by project phase for team confirmation.</i>"
)
DATASET = "[Insert published Hugging Face Dataset URL.]"
ONLINE = "[Insert verified alias and accuracy on url_val16k.]"
BASELINE = "75.50%"
BOARD = "https://huggingface.co/spaces/cis5190-fall26/NewsHeadlineClassifier"
REPO = "https://github.com/rhyschu/News-Source-Classification"
INK = "#16314A"
ACCENT = "#006D69"
MUTED = "#455567"
RULE = "#CBD5DE"
WIDTH = 480


def style(name, font="Times-Roman", size=11.5, leading=15, **kwargs):
    return ParagraphStyle(name, fontName=font, fontSize=size, leading=leading,
                          textColor=colors.HexColor(INK), **kwargs)


STYLES = {
    "body": style("body", spaceAfter=9),
    "title": style("title", "Times-Bold", 31, 35, spaceAfter=11),
    "deck": style("deck", "Times-Roman", 13, 17, spaceAfter=13),
    "h1": style("section", "Times-Bold", 23, 27, spaceAfter=12),
    "h2": style("subsection", "Helvetica-Bold", 10.4, 13, spaceBefore=7, spaceAfter=5),
    "tag": style("tag", "Helvetica-Bold", 9, 12, spaceAfter=7),
    "caption": style("caption", "Times-Italic", 10.5, 13.5, spaceAfter=8),
    "cell": style("cell", "Times-Roman", 10.5, 12.5),
    "cell_header": style("cell_header", "Helvetica-Bold", 9, 11),
    "center": style("center", "Times-Italic", 11, 16, alignment=TA_CENTER, spaceAfter=10),
    "ref": style("ref", "Times-Roman", 10.3, 13, spaceAfter=5),
}
story = []


def p(text, kind="body"):
    story.append(Paragraph(text, STYLES[kind]))


def section(number, title):
    p(f"SECTION {number}", "tag")
    p(title, "h1")


def table(rows, widths):
    values = [[Paragraph(str(cell), STYLES["cell_header" if i == 0 else "cell"])
               for cell in row] for i, row in enumerate(rows)]
    item = Table(values, colWidths=widths, hAlign="LEFT")
    item.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#DDE9EF")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#F3F7F8")]),
        ("LINEBELOW", (0, 0), (-1, 0), 0.65, colors.HexColor(RULE)),
        ("LINEBELOW", (0, -1), (-1, -1), 0.65, colors.HexColor(RULE)),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ("LEFTPADDING", (0, 0), (-1, -1), 8),
        ("RIGHTPADDING", (0, 0), (-1, -1), 8),
    ]))
    story.append(item)
    story.append(Spacer(1, 7))


def plot(kind):
    fig = Figure(figsize=(6.67, 2.38), layout="constrained")
    ax = fig.subplots()
    ax.grid(axis="y", color="#E0E7ED")
    ax.set_axisbelow(True)
    ax.set_ylabel("Accuracy (%)", fontsize=10, color=INK)
    ax.tick_params(labelsize=9, colors=MUTED, length=0)
    for key in ("top", "right"):
        ax.spines[key].set_visible(False)
    for key in ("left", "bottom"):
        ax.spines[key].set_color(RULE)
    if kind == "models":
        x = range(3)
        y = [74.30, 86.10, 86.80]
        ax.plot(x, y, marker="o", color=ACCENT, lw=2.1, ms=6)
        ax.set_xticks(list(x), ["Course baseline\n(local checkpoint)", "Pooled sparse\nlinear ensemble", "Corpus-gated\nmixture"])
        ax.set_xlim(-.24, 2.24)
        ax.set_ylim(71, 90)
        for i, value in enumerate(y):
            ax.annotate(f"{value:.2f}%", (i, value), xytext=(0, 9), textcoords="offset points",
                        ha="center", fontsize=10, color=INK, weight="bold")
    else:
        x = [1978, 3955, 5931, 7909]
        series = [
            ([84.150, 85.767, 86.467, 86.800], "All validation", ACCENT, "o"),
            ([81.602, 83.605, 84.420, 85.031], "Course-provided subset", "#71437D", "s"),
            ([86.608, 87.852, 88.441, 88.507], "Sitemap subset", "#2A547D", "^"),
        ]
        for y, label, color, marker in series:
            ax.plot(x, y, label=label, marker=marker, color=color, lw=1.8, ms=4.5)
        ax.set_ylim(80, 90.3)
        ax.set_xticks(x, [f"{i:,}" for i in x])
        ax.set_xlabel("Training rows", fontsize=10, color=INK)
        ax.legend(frameon=False, fontsize=8, loc="upper left", ncol=3)
    buffer = BytesIO()
    fig.savefig(buffer, format="png", dpi=230, facecolor="white")
    buffer.seek(0)
    img = Image(buffer, width=WIDTH, height=171)
    img.hAlign = "LEFT"
    story.append(img)


def page(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(colors.HexColor(RULE))
    canvas.line(66, 50, 546, 50)
    canvas.setFillColor(colors.HexColor(MUTED))
    canvas.setFont("Helvetica", 8.5)
    canvas.drawString(66, 34, "CIS 5190  /  FALL 2026  /  NEWS SOURCE CLASSIFICATION")
    canvas.drawRightString(546, 34, f"{doc.page} / 5")
    canvas.restoreState()


# Page 1
p("CIS 4190/5190  /  APPLIED MACHINE LEARNING  /  FALL 2026", "tag")
p("News Source Classification", "title")
p("Predicting Fox News and NBC News from URL headline text", "deck")
p(f"<b>Project 2 (Track B)</b> &nbsp; | &nbsp; {TEAM}")
p("<b>Abstract.</b> We classify the publisher of a news article when only the headline portion of its URL is visible. We combined 4,800 course-provided links with 5,200 links collected from publisher sitemaps. A mixture of four sparse logistic regressions reached <b>86.80%</b> accuracy on 2,000 local validation articles, compared with <b>74.30%</b> for the course baseline checkpoint under the same evaluator. Our exploratory experiments found that the two collection sources generalize differently. Adding sitemap data improved overall accuracy while accuracy on the course-provided subset stayed near 85%.")
p("1. Data collection and curation", "h2")
p("We used each publisher's sitemap index and the XML files that list its articles. The collection notebook accepts URLs from the two expected hosts, skips URLs already present in the starter set or previously collected, and stops at 2,600 additions per publisher. It waits one second between sitemap requests. This produces balanced additions, although selecting in sitemap order may concentrate particular periods and sections.")
table([
    ["Source or split", "Fox News", "NBC News", "Total"],
    ["Course-provided links", "2,372", "2,428", "4,800"],
    ["New sitemap links", "2,600", "2,600", "5,200"],
    ["Combined corpus", "4,972", "5,028", "10,000"],
    ["Train CSV before overlap filtering", "3,989", "4,011", "8,000"],
    ["Local validation CSV", "983", "1,017", "2,000"],
], [244, 80, 80, 76])
p("Table 1. The two source rows sum to the corpus total. The last two rows partition that same corpus.", "caption")
p("We labeled the original URLs using their hostnames. To construct an input, we kept the last path component, URL-decoded it, stripped common page extensions, split on hyphens or underscores, and removed segments containing digits. The model lowercases and tokenizes the resulting text. We retained function words because they can indicate headline style. At inference the model receives one title per row in the original order, with publisher, section and article ID excluded.")
story.append(PageBreak())

# Page 2
section("02", "Model design and selection")
p("The course's baseline averages embeddings of hashed tokens before applying a small feedforward network. Our first alternative combined a regularized logistic regression and linear SVM family using richer sparse features. To address the differences between the starter data and the scraped data, we then trained a mixture in which different linear predictors specialize in the two collection sources.")
p("Sparse title representation", "h2")
p("We hash three feature families into separate namespaces using CRC32. The lexical features include unigrams, adjacent and skip bigrams, and first and last words. Character features are within-word 3- to 5-grams with boundary markers. Style features include title length, token count, last-word shape and patterns of function words. Each family uses binary occurrence features and is normalized by the square root of its number of active features. We rescale features using smoothed class-conditional document frequencies estimated inside each training fold, then fold the scaling into the fitted coefficients.")
p("Collection-aware mixture", "h2")
table([
    ["Component", "Training subset", "Output"],
    ["Gate <i>g</i>", "All rows with known collection origin", "Probability of course-provided origin"],
    ["Course expert <i>p</i><sub>c</sub>", "Course-provided rows only", "NBC score for course-like headlines"],
    ["Sitemap expert <i>p</i><sub>s</sub>", "New sitemap rows only", "NBC score for sitemap-like headlines"],
    ["Pooled predictor <i>p</i><sub>a</sub>", "All training rows", "NBC score across both sources"],
], [120, 163, 197])
p("The combined NBC score is <b>S = w[g p<sub>c</sub> + (1 - g)p<sub>s</sub>] + (1 - w)p<sub>a</sub></b>. The prediction is NBC if S exceeds the selected threshold, and Fox News otherwise. The gate estimates collection origin from the title itself. Dataset membership is used to fit the gate and experts during training.")
p("Hyperparameter selection and deployment", "h2")
p("Three-fold stratified group cross-validation (seed 42) compared 54 settings. We evaluated <i>C</i> in {1, 4, 16}, Naive Bayes feature reweighting exponents in {0, 0.75}, mixture weights in {0.50, 0.75, 1.00}, and thresholds in {0.45, 0.50, 0.55}. Blend and threshold choices reuse out-of-fold predictions from the six fitted settings. The selected values were <i>C</i> = 16, exponent = 0.75, blend = 0.50 and threshold = 0.55, with <b>86.83%</b> out-of-fold accuracy.")
p("The CPU inference class uses NumPy and PyTorch. Its four weight vectors, biases, mixture weight and threshold fit into one PyTorch checkpoint of approximately 6.1 MiB. The checkpoint for local evaluation keeps the validation set separate. A second checkpoint refits the same configuration on all 10,000 rows for leaderboard evaluation.")
story.append(PageBreak())

# Page 3
section("03", "Evaluation and model comparisons")
p("We shuffled the pooled URLs with seed 42 and reserved 2,000 rows for local validation. The raw URL sets did not overlap. After case and token normalization, 91 training rows matched a validation title and were excluded from model selection and held-out training, leaving <b>7,909 training rows</b>. Cross-validation grouped identical normalized titles in the same fold. The local evaluator strips the URL to the data visible to the leaderboard before calling the model.")
plot("models")
p("Figure 1. Local accuracy across the three main development milestones, including the course baseline. All checkpoints were scored on the same 2,000 validation titles.", "caption")
table([
    ["Model", "Correct / 2,000", "Accuracy"],
    ["Course baseline checkpoint", "1,486", "74.30%"],
    ["Pooled sparse linear ensemble", "1,722", "86.10%"],
    ["XGBoost using text and style features", "1,689", "84.45%"],
    ["PyTorch MLP using the same text and style features", "1,676", "83.80%"],
    ["Corpus-gated logistic mixture", "<b>1,736</b>", "<b>86.80%</b>"],
], [285, 111, 84])
p("The mixture improved local accuracy by <b>12.50 percentage points</b> over the course checkpoint and by <b>0.70 points</b> over our pooled model. It correctly classified 810/983 Fox News titles and 926/1,017 NBC titles. A local CPU rerun measured roughly 0.08 ms/title. The separately tuned XGBoost and MLP variants trailed the sparse linear models on this split.")
p("The grading benchmark is the official News leaderboard. Its public <i>url_val16k</i> table listed a baseline of <b>75.50%</b> on 8,000 hidden titles in the December 4 snapshot. Local scores are measured on the independently assembled 2,000-row split. <b>Team leaderboard result:</b> " + ONLINE)
story.append(PageBreak())

# Page 4
section("04", "Exploration: does the source of extra data matter?")
p("Collecting more URLs can increase the size of the training set and change its distribution at the same time. We tested whether a classifier trained on one collection source would transfer to the other, and whether adding more sitemap rows would help on the course-provided subset.")
p("Matched training sizes reveal a transfer gap", "h2")
p("We trained the same pooled linear ensemble with 3,706 class-balanced titles from each source in turn and evaluated it on both validation subsets. Source tags came from membership in the course's original URL list. The validation subsets remained fixed.")
table([
    ["Training corpus (3,706 rows)", "Course subset (982)", "Sitemap subset (1,018)"],
    ["Course-provided only", "<b>84.32%</b>", "76.33%"],
    ["New sitemap links only", "70.57%", "<b>88.61%</b>"],
], [236, 120, 124])
p("Table 2. Accuracy on each validation subset when training pool size and class balance are matched.", "caption")
p("Switching to sitemap-only training cost <b>13.75 points</b> on course-provided validation titles and gained <b>12.28 points</b> on sitemap validation titles. Differences in topic coverage, time period and URL formatting are possible explanations. The experiment measures transfer between the two observed collections and does not isolate those mechanisms.")
plot("curve")
p("Figure 2. Learning curves for the final mixture with fixed hyperparameters. We subsampled within publisher and collection source. The first three sizes average three seeded draws. The last uses all eligible training rows.", "caption")
p("To test the effect of extra scraping directly, we held all 3,736 eligible course training rows fixed and increased sitemap training from 1,044 to 4,173 rows. Overall accuracy rose from <b>84.20% to 86.80%</b>. Sitemap accuracy rose from <b>83.04% to 88.51%</b>, while course accuracy was <b>85.40% and 85.03%</b> at the two endpoints. Data volume helped most on the collection source it expanded.")
story.append(PageBreak())

# Page 5
section("05", "Interpretation and reproducibility")
p("What the classifier learns", "h2")
p("A URL headline can carry both topic and editorial style. In the local validation split, 101 NBC titles and 28 Fox News titles were exactly 70 characters after preprocessing. Among titles longer than 70 characters, 613 were Fox News and 53 were NBC. This supports representing precise lengths and last-word shapes. It also identifies a risk for transfer when a publisher changes its URL generation policy.")
p("The pooled model and the mixture make different errors. The mixture corrected 30 additional Fox News predictions in aggregate while losing 16 correct NBC predictions. One successful example was <i>best amazon labor day sales</i>, which the final model assigned to NBC. It misclassified the Fox News example <i>ohio woman celebrates birthday fireball shots life of party</i> as NBC. Short headlines and topics covered by both publishers can leave few distinctive cues.")
p("Limits and next experiment", "h2")
p("Articles may still share events and similar wording across the split after exact-title grouping. The random split also keeps both collection sources in validation and offers no independent test of performance on future headlines. A follow-up should sample both publishers across matching months and topics, keep entire time blocks or event groups out of training, and compare the mixture with the pooled classifier within each held-out slice. Publishing the splits and recording the official leaderboard result would make local and hosted evaluation easier to compare.")
p("Team contributions", "h2")
p(CONTRIBUTIONS)
p("Code, dataset and evaluation references", "h2")
p(f'<b>Code.</b> The accompanying code archive contains the sitemap notebook, the raw CSV splits, training code, the baseline, and the CPU evaluator. The starting repository is <a href="{REPO}" color="{ACCENT}">rhyschu/News-Source-Classification</a>.', "ref")
p(f"<b>Hugging Face Dataset.</b> {DATASET}", "ref")
p(f'<b>Benchmark.</b> CIS 4190/5190 Fall 2026 project specification, Sections 1.3–1.7, 2 and 4. <a href="{BOARD}" color="{ACCENT}">News Source Classification leaderboard</a> (public baseline snapshot, December 4, 2026).', "ref")
p("<b>Reproduction.</b> In <font name='Courier'>News-Source-Mixture/</font>, run <font name='Courier'>python train.py --folds 3 --seed 42 --refit-all --output run/model.pt</font>. Evaluate <font name='Courier'>run/model.pt</font> on <font name='Courier'>data/validation.csv</font> using <font name='Courier'>eval_project_b.py</font>.", "ref")


if __name__ == "__main__":
    doc = SimpleDocTemplate(str(OUT / "CIS5190_News_Source_Classification_Report.pdf"),
                            pagesize=letter, leftMargin=60, rightMargin=60,
                            topMargin=47, bottomMargin=64,
                            title="News Source Classification", author=TEAM)
    doc.build(story, onFirstPage=page, onLaterPages=page)
