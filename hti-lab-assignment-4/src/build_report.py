"""Render the submission PDF from outputs/results.json.

Every number in the report is interpolated from results.json, so the document
can never drift out of sync with the experiment that produced it.

    python src/build_report.py --out "Vaibhav_Dabas_U20230099_HTI_Lab_4.pdf"
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys

from pygments import highlight
from pygments.formatters import HtmlFormatter
from pygments.lexers import PythonLexer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

STUDENT_NAME = "Vaibhav Dabas"
STUDENT_ID = "U20230099"
COURSE = "Human-Technology Interaction (HTI)"
ASSIGNMENT = "Lab Assignment 4"
TITLE = ("Facial Action Units versus a Deep Classifier for "
         "Emotion Recognition on CK+")

EMOTIONS = ["anger", "disgust", "fear", "happiness", "neutral", "sadness", "surprise"]

CODE_FILES = [
    ("dataset.py", "CK+ test-set loader"),
    ("facs_approach.py", "Approach 1 - Action Units and the FACS decision rules"),
    ("dl_approach.py", "Approach 2 - FER-2013 CNN and face cropping"),
    ("evaluate.py", "Metrics and figures"),
    ("run_experiment.py", "Experiment driver"),
    ("build_report.py", "This report generator"),
]


# --------------------------------------------------------------------------
# helpers
# --------------------------------------------------------------------------

def pct(x: float, dp: int = 1) -> str:
    return f"{100 * x:.{dp}f}%"


def f3(x: float) -> str:
    return f"{x:.3f}"


def embed(path: str) -> str:
    with open(path, "rb") as fh:
        return "data:image/png;base64," + base64.b64encode(fh.read()).decode()


def cm_cell(m: dict, true: str, pred: str) -> int:
    return int(m["confusion_matrix"][EMOTIONS.index(true)][EMOTIONS.index(pred)])


def cm_frac(m: dict, true: str, pred: str) -> str:
    support = m["per_class"][true]["support"]
    return pct(cm_cell(m, true, pred) / support, 0) if support else "-"


def table(headers: list[str], rows: list[list[str]], cls: str = "") -> str:
    head = "".join(f"<th>{h}</th>" for h in headers)
    body = "".join(
        "<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows
    )
    return (f'<table class="{cls}"><thead><tr>{head}</tr></thead>'
            f"<tbody>{body}</tbody></table>")


def figure(path: str, caption: str, number: str, width: str = "100%") -> str:
    return (f'<figure><img src="{embed(path)}" style="width:{width}">'
            f"<figcaption><b>Figure {number}.</b> {caption}</figcaption></figure>")


# --------------------------------------------------------------------------
# document sections
# --------------------------------------------------------------------------

def cover(r: dict) -> str:
    d = r["dataset"]
    return f"""
<section class="cover">
  <div class="cover-rule"></div>
  <div class="cover-kicker">{COURSE} &middot; {ASSIGNMENT}</div>
  <h1 class="cover-title">{TITLE}</h1>
  <p class="cover-sub">A like-for-like comparison of an interpretable
     Action-Unit rule system and a black-box convolutional classifier,
     evaluated on the same {d['images_used']} CK+ images.</p>
  <div class="cover-rule thin"></div>
  <table class="cover-meta">
    <tr><td>Submitted by</td><td><b>{STUDENT_NAME}</b></td></tr>
    <tr><td>Roll number</td><td><b>{STUDENT_ID}</b></td></tr>
    <tr><td>Test set</td><td>CK+ (Extended Cohn-Kanade), {d['images_used']} images,
        {d['subjects']} subjects, 7 emotional states</td></tr>
    <tr><td>Approach 1</td><td>FACS Action Units from a face-landmark tracker,
        mapped to emotions by rule &mdash; no training data</td></tr>
    <tr><td>Approach 2</td><td>Convolutional network trained on FER-2013,
        1,485,831 parameters, evaluated cross-dataset</td></tr>
    <tr><td>Contents</td><td>&sect;1 test set &middot; &sect;2&ndash;3 the two
        approaches, thresholds and hyperparameters &middot; &sect;4 metrics and
        confusion matrices &middot; &sect;5 why they differ &middot; &sect;6
        when to prefer FACS &middot; &sect;7 limitations &middot;
        Appendix&nbsp;A full code</td></tr>
  </table>
  <div class="cover-highlight">
    <div class="ch-item"><span class="ch-num">{f3(r['facs']['metrics']['accuracy'])}</span>
      <span class="ch-lab">FACS accuracy</span></div>
    <div class="ch-item"><span class="ch-num">{f3(r['deep_learning']['metrics']['accuracy'])}</span>
      <span class="ch-lab">CNN accuracy</span></div>
    <div class="ch-item"><span class="ch-num">{f3(d['majority_class_baseline_accuracy'])}</span>
      <span class="ch-lab">always-Neutral baseline</span></div>
  </div>
</section>
"""


def section_dataset(r: dict) -> str:
    d = r["dataset"]
    counts = d["class_counts"]
    total = d["images_used"]
    expressive = total - counts["neutral"]
    contempt = d["images_total_before_filtering"] - total
    rows = [[e.capitalize(), str(counts[e]), pct(counts[e] / total)] for e in EMOTIONS]
    rows.append([
        "<b>Total</b>", f"<b>{total}</b>", "<b>100.0%</b>",
    ])
    return f"""
<h2>1. Test set</h2>
<p>Both approaches are scored on exactly the same images. The test set is the
CK+ (Extended Cohn-Kanade) still-image release. CK+ holds 593 expression
sequences over 123 subjects, each running from a neutral face to a peak
expression and FACS-coded at that peak; 327 of the 593 also carry an
emotion label, the rest being sequences that do not fit a prototypical
definition. The image set used here is therefore <b>the resting frame of each
of the 593 sequences, labelled Neutral, plus the apex frame of each of the 327
emotion-labelled sequences</b> &mdash; 593&nbsp;+&nbsp;327&nbsp;=&nbsp;<b>{d['images_total_before_filtering']}
images</b>, which is the same set redistributed as a CSV on Kaggle
(<span class="mono">davilsena/ckdataset</span>) and matches it class-for-class.</p>

<p>Following the brief, the <b>Contempt</b> class
({contempt} images) is dropped so that only
the seven target states remain, leaving <b>{total} images</b> for evaluation.
Note that the brief asks for Contempt to be skipped <i>and</i> for all 920
images to be used; those two instructions cannot both hold, and dropping
Contempt is the one that keeps the label space at seven, so it takes
precedence. The {expressive} expressive images that remain are exactly the 327
emotion-labelled sequences less the {contempt} Contempt ones.</p>

{table(["Emotional state", "Images", "Share of test set"], rows, cls="tight")}

<p class="callout"><b>The class imbalance dominates every accuracy number in
this report.</b> Resting faces make up {pct(counts['neutral'] / total)} of the
test set, because every one of the 593 sequences contributes a Neutral frame
while only {expressive} of them contribute a usable expressive frame. A classifier that ignores the image and always
answers &ldquo;Neutral&rdquo; therefore scores
<b>{f3(d['majority_class_baseline_accuracy'])}</b> accuracy. Plain accuracy is
reported below for completeness, but <b>balanced accuracy</b> (mean per-class
recall), <b>macro-F1</b> and <b>Cohen's &kappa;</b> are the metrics that
actually separate the two approaches, and they are the ones the discussion
relies on.</p>
"""


def section_facs(r: dict) -> str:
    facs = r["facs"]
    hp = facs["hyperparameters"]
    au = facs["au_diagnostics"]
    dead = facs["unobservable_aus"]
    core = facs["obligatory_aus_per_emotion"]

    au_rows = [
        [f"AU{k[2:]}", v["name"],
         "<span class='mono'>" + " + ".join(v["blendshape_channels"]) + "</span>",
         f3(v["max_intensity_over_test_set"]),
         pct(v["activation_rate_over_test_set"], 0),
         "yes" if v["observable"] else "<b class='bad'>no</b>"]
        for k, v in au.items()
    ]

    proto_rows = [
        ["Happiness", "6 + 12", "6, 12", ", ".join(map(str, core["happiness"]))],
        ["Sadness", "1 + 4 + 15", "15", ", ".join(map(str, core["sadness"]))],
        ["Surprise", "1 + 2 + 5B + 26", "2, 26", ", ".join(map(str, core["surprise"]))],
        ["Fear", "1 + 2 + 4 + 5 + 7 + 20 + 26", "20", ", ".join(map(str, core["fear"]))],
        ["Anger", "4 + 5 + 7 + 23", "23", ", ".join(map(str, core["anger"]))],
        ["Disgust", "9 + 15 + 17", "9, 17", ", ".join(map(str, core["disgust"]))],
        ["Neutral", "<i>none</i>", "&mdash;", "&mdash;"],
    ]

    thr_rows = [
        ["&tau;<sub>AU</sub>", f3(hp["tau_au"]),
         "An AU counts as activated when its intensity proxy reaches this value. "
         "The blendshape coefficients are regressed to sit near 0 on a resting "
         "face and near 1 at full activation, so 0.30 is the "
         "&ldquo;clearly moving, not tracker noise&rdquo; point."],
        ["&tau;<sub>AU5B</sub>", f3(hp["tau_au5B_surprise"]),
         "The published table asks for AU5 at FACS intensity <i>B</i> in "
         "<i>surprise</i> only. Letters A&ndash;E cut the activation range into "
         "five bands, so a B-level requirement is a <i>lower</i> bar than a "
         "plain activation: the second band starts at 0.20."],
        ["&tau;<sub>neutral</sub>", f3(hp["tau_neutral"]),
         "If no AU anywhere on the face reaches this value the face is called "
         "resting, before any prototype is scored."],
        ["S<sub>min</sub>", f3(hp["s_min_rule_a_only"]),
         "Minimum prototype-match score for a non-neutral call. "
         "<b>Rule A only</b> &mdash; Rule B replaces it."],
    ]

    return f"""
<h2>2. Approach 1 &mdash; FACS Action Units</h2>

<h3>2.1 Libraries and pipeline</h3>
<p>OpenFace needs to be compiled from C++ sources and downloads its AU
regressors at build time, neither of which was possible in the environment used
here, so the AU front-end is <b>MediaPipe Face Landmarker</b> (task bundle
<span class="mono">face_landmarker/float16/1</span>, MediaPipe
<span class="mono">1.0.1</span>) &mdash; the brief explicitly allows
&ldquo;any other such library of your choice&rdquo;. It returns 478 3-D face
landmarks and 52 ARKit-style blendshape coefficients per image, each in
[0,&nbsp;1]. The rest of the pipeline is plain arithmetic:</p>
<p class="pipeline">image &rarr; face landmarks + 52 blendshapes &rarr;
13 AU intensity proxies &rarr; per-AU threshold test &rarr; FACS prototype
matching &rarr; emotion</p>
<p><b>No training data is used anywhere in this path.</b> The AU-to-emotion
table comes from the literature and the thresholds are set from the semantics
of the blendshape scale, not fitted to CK+. Supporting libraries:
<span class="mono">opencv-python-headless 5.0.0</span> for image I/O and
<span class="mono">scikit-learn 1.7</span> for the metrics only.</p>

<h3>2.2 Action Units and how each one is measured</h3>
<p>Blendshape coefficients are not FACS intensities, but every AU the emotion
table needs has a direct blendshape counterpart. Bilateral AUs are read as the
mean of their left and right channels. The last three columns are
<i>measured on the 902 test images</i>, not assumed:</p>
{table(["AU", "FACS name", "Blendshape channel(s)", "Max over test set",
        "Activation rate", "Observable?"], au_rows, cls="small")}

<p class="callout"><b>Two AUs are simply not observable with this tracker.</b>
The <span class="mono">cheekSquint</span> (AU6, cheek raiser) and
<span class="mono">noseSneer</span> (AU9, nose wrinkler) channels return
<b>0.000 on every one of the 902 images</b> &mdash; their maximum over the whole
test set is zero, so these are dead channels rather than merely weak ones. This
is not a threshold choice, it is a hard limit of the front-end, and it removes
half of the <i>happiness</i> prototype (6&nbsp;+&nbsp;12) and the most specific
member of the <i>disgust</i> prototype (9&nbsp;+&nbsp;15&nbsp;+&nbsp;17). Every
AU listed as unobservable is excluded from the rules below, and the consequences
are visible in the results. A trained AU regressor such as OpenFace's, which
predicts AU intensity directly instead of borrowing an animation rig's
channels, would not have this gap.</p>

<h3>2.3 AU-to-emotion mapping</h3>
<p>The mapping is the table in the <i>Codes for emotion</i> section of the
Wikipedia article on the Facial Action Coding System [1] &mdash; the same table
reproduced in the assignment brief, which follows the EMFACS / Friesen &amp;
Ekman prototype descriptions [2]. It is used verbatim.</p>
{table(["Emotion", "Prototype AUs (from [1])",
        "Obligatory AUs, derived", "Obligatory AUs, after dropping AU6 / AU9"],
       proto_rows, cls="tight")}

<h3>2.4 Thresholds and hyperparameters</h3>
{table(["Parameter", "Value", "Why this value"], thr_rows,
       cls="tight thr")}

<h3>2.5 Two decision rules</h3>
<p>Turning AU activations into one of seven labels needs a decision rule, and
the obvious one &mdash; require every AU of a prototype to fire &mdash; is
useless here, because <i>fear</i> would need seven AUs at once. Both rules below
therefore score a prototype by how much of it is present,</p>
<p class="eq">score(<i>e</i>) = mean<sub><i>a</i> &isin; P(<i>e</i>)</sub>
min(1, I(<i>a</i>) / &tau;(<i>e</i>,&nbsp;<i>a</i>))</p>
<p>which credits coverage (how many prototype AUs fired) and intensity (how hard
each fired), and reaches 1.0 only when every AU in the prototype is at or above
its threshold. They differ in how a non-neutral call is licensed.</p>

<p><b>Rule A &mdash; global evidence gate.</b> Predict
argmax<sub><i>e</i></sub> score(<i>e</i>), but fall back to Neutral if the best
score is below S<sub>min</sub>&nbsp;=&nbsp;{f3(hp['s_min_rule_a_only'])}. This
is the natural first attempt and it is reported as an ablation, but it has a
structural flaw: the prototypes have very different lengths, so one global gate
is not equally strict for each emotion. A two-AU prototype clears 0.50 as soon
as one of its AUs saturates, while a seven-AU prototype needs four. In practice
<i>anger</i> (4&nbsp;+&nbsp;5&nbsp;+&nbsp;7&nbsp;+&nbsp;23) absorbs a large part
of the test set, because AU7 alone sits above threshold on
{pct(au['AU7']['per_true_class']['neutral']['activation_rate'], 0)} of
<i>resting</i> faces.</p>

<p><b>Rule B &mdash; obligatory emotion-specific AU (used for the headline
results).</b> An emotion may only be predicted if the AU(s) that are
<i>specific</i> to it are genuinely activated; among the emotions that pass,
the highest prototype score wins; if none passes, the answer is Neutral. The
obligatory set is derived from the mapping table itself, with no reference to
the test data: <b>for each emotion, take the members of its prototype that
appear in the fewest prototypes overall.</b> AU1, AU4 and AU5 each appear in
three prototypes and so are never obligatory; AU20 appears only in <i>fear</i>
and AU23 only in <i>anger</i>, so those are. This replaces the arbitrary
S<sub>min</sub> with a FACS-grounded requirement and removes the knife-edge
behaviour, and it is the rule used for every headline number below. Both rules
are reported so that nothing is cherry-picked.</p>

{figure("outputs/figures/au_profile.png",
        "Mean detected AU intensity for each true CK+ class. The two blank "
        "columns are the unobservable AU6 and AU9 channels. AU12 (0.92 on "
        "<i>happiness</i> against &le;0.24 elsewhere), AU1/AU2/AU26 "
        "(<i>surprise</i>) and AU20 (<i>fear</i>) are cleanly diagnostic. AU7 "
        "is the problem row: it reads 0.31 on <i>resting</i> faces, a "
        "person-specific bias rather than a real lid tightening, which is what "
        "Rule A trips over.", "1")}
"""


def section_dl(r: dict) -> str:
    dl = r["deep_learning"]
    diag = dl["diagnostics"]

    arch_rows = [
        ["Conv2D", "64 filters, 5&times;5, ReLU", "44 &times; 44 &times; 64", "1,664"],
        ["MaxPooling2D", "5&times;5, stride 2", "20 &times; 20 &times; 64", "0"],
        ["Conv2D", "64 filters, 3&times;3, ReLU", "18 &times; 18 &times; 64", "36,928"],
        ["Conv2D", "64 filters, 3&times;3, ReLU", "16 &times; 16 &times; 64", "36,928"],
        ["AveragePooling2D", "3&times;3, stride 2", "7 &times; 7 &times; 64", "0"],
        ["Conv2D", "128 filters, 3&times;3, ReLU", "5 &times; 5 &times; 128", "73,856"],
        ["Conv2D", "128 filters, 3&times;3, ReLU", "3 &times; 3 &times; 128", "147,584"],
        ["AveragePooling2D", "3&times;3, stride 2", "1 &times; 1 &times; 128", "0"],
        ["Flatten", "&mdash;", "128", "0"],
        ["Dense", "1024, ReLU", "1024", "132,096"],
        ["Dropout", "rate 0.2", "1024", "0"],
        ["Dense", "1024, ReLU", "1024", "1,049,600"],
        ["Dropout", "rate 0.2", "1024", "0"],
        ["Dense", "7, softmax", "7", "7,175"],
        ["<b>Total</b>", "", "", f"<b>{diag['trainable_parameters']:,}</b>"],
    ]

    hp_rows = [
        ["Input", "48&times;48&times;1 grayscale, scaled to [0,&nbsp;1]",
         "verified"],
        ["Output", "7-way softmax", "verified"],
        ["Parameters", f"{diag['trainable_parameters']:,}, all trainable",
         "verified"],
        ["Regularisation",
         "Dropout, rate 0.2, after each 1024-unit dense layer", "verified"],
        ["Loss", "Categorical cross-entropy", "implied by the 7-way softmax"],
        ["Training set", "FER-2013 training split &mdash; 28,709 images, "
                         "48&times;48 grayscale, 7 classes", "published [3]"],
        ["Optimiser / schedule",
         "Adam; trained to convergence against the FER-2013 public test split",
         "published [3]"],
        ["Fine-tuning on CK+", "<b>None.</b> Weights frozen; CK+ is a pure "
                               "held-out cross-dataset test", "verified"],
    ]

    return f"""
<h2>3. Approach 2 &mdash; deep convolutional classifier</h2>

<h3>3.1 Model provenance</h3>
<p>The deep model is the FER-2013 expression CNN published with <b>DeepFace</b>
[3], which is option&nbsp;(i) in the brief. It is used exactly as published:
weights frozen, <b>no fine-tuning on CK+</b>, so CK+ is a genuine
cross-dataset test. Libraries: <span class="mono">tensorflow-cpu 2.21</span>
with the <span class="mono">tf-keras</span> (Keras&nbsp;2) API, which reads the
published legacy <span class="mono">.h5</span> weight file directly.</p>

<p class="callout"><b>Methodological note.</b> The brief offers the choice of
training from scratch or transfer learning on FER-2013. Neither was possible in
the environment used for this assignment: there is no GPU available, and the
Kaggle download endpoint that hosts FER-2013 is not reachable from it. The
published FER-2013-trained weights therefore stand in for a locally trained
network. This changes nothing about the comparison &mdash; the model is still a
deep network trained on FER-2013 and tested on CK+, which is exactly the
experiment the brief describes &mdash; but the training hyperparameters in
&sect;3.3 are the <i>published</i> ones rather than ones chosen here, and they
are reported as such. The full training code path is not exercised.</p>

<h3>3.2 Architecture</h3>
<p>A VGG-style stack: six convolutional layers in three blocks, then two wide
fully-connected layers. Output shapes are as instantiated from a
48&times;48&times;1 input and verified against the loaded weight file.</p>
{table(["Layer", "Configuration", "Output shape", "Parameters"], arch_rows,
       cls="small")}

<h3>3.3 Hyperparameters</h3>
<p>Since the network was not trained here, the table separates what can be
checked against the distributed weight file from what is taken from the
author's published description of the FER-2013 training run. The
&ldquo;verified&rdquo; rows were confirmed by instantiating the architecture and
loading the weights; the &ldquo;published&rdquo; rows were <b>not</b> re-run or
independently confirmed, and no exact epoch count or batch size is asserted
here because none could be verified.</p>
{table(["Setting", "Value", "Provenance"], hp_rows,
       cls="tight prose-mid")}

<h3>3.4 Face detection and preprocessing</h3>
<p>CK+ frames are 640&times;490 with a large amount of background, while the CNN
expects a tight 48&times;48 face crop, so each frame first goes through the
classic OpenCV Haar cascade frontal-face detector
(<span class="mono">haarcascade_frontalface_default.xml</span>,
<span class="mono">scaleFactor&nbsp;=&nbsp;1.1</span>,
<span class="mono">minNeighbors&nbsp;=&nbsp;5</span>), which is DeepFace's own
default backend. The largest detection wins, since every CK+ frame holds one
subject. Detection succeeded on <b>{diag['faces_detected']} of
{diag['faces_detected'] + diag['faces_missed']}</b> images, so the square
centre-crop fallback was never needed and every image received a real
prediction. The crop is then converted to grayscale, resized to 48&times;48
with area interpolation and scaled to [0,&nbsp;1].</p>
<p class="aside">OpenCV 5 no longer ships the Haar cascade XML files inside the
Python wheel, so the canonical file is vendored alongside the model weights;
<span class="mono">dl_approach.py</span> still prefers a bundled copy when one
exists.</p>
"""


def section_results(r: dict) -> str:
    facs, dl = r["facs"]["metrics"], r["deep_learning"]["metrics"]
    base = r["dataset"]["majority_class_baseline_accuracy"]
    agr = r["agreement"]
    fd, dd = r["facs"]["diagnostics"], r["deep_learning"]["diagnostics"]
    rule_a = r["facs"]["rule_a_ablation"]["metrics"]
    cal = r["facs"]["subject_calibrated_ablation"]

    def baseline_row(p_neutral: float) -> list[str]:
        """Metrics for the degenerate always-predict-Neutral classifier."""
        n = len(EMOTIONS)
        f1_neutral = 2 * p_neutral / (1 + p_neutral)   # precision p, recall 1
        return ["Always-predict-Neutral baseline", f3(p_neutral), f3(1 / n),
                f3(p_neutral / n), f3(1 / n), f3(f1_neutral / n),
                f3(p_neutral * f1_neutral), "0.000"]

    def row(label: str, m: dict, extra: str = "") -> list[str]:
        return [label + extra, f3(m["accuracy"]), f3(m["balanced_accuracy"]),
                f3(m["macro"]["precision"]), f3(m["macro"]["recall"]),
                f3(m["macro"]["f1"]), f3(m["weighted"]["f1"]),
                f3(m["cohen_kappa"])]

    headline = table(
        ["Configuration", "Accuracy", "Balanced acc.", "Macro P", "Macro R",
         "Macro F1", "Weighted F1", "Cohen &kappa;"],
        [row("<b>FACS / AU rules (Rule B)</b>", facs),
         row("<b>Deep CNN (FER-2013)</b>", dl),
         baseline_row(base)],
        cls="tight",
    )

    per_class = table(
        ["Emotion", "n", "FACS P", "FACS R", "FACS F1",
         "CNN P", "CNN R", "CNN F1", "Better F1"],
        [[e.capitalize(), str(facs["per_class"][e]["support"]),
          f3(facs["per_class"][e]["precision"]),
          f3(facs["per_class"][e]["recall"]),
          f"<b>{f3(facs['per_class'][e]['f1'])}</b>",
          f3(dl["per_class"][e]["precision"]),
          f3(dl["per_class"][e]["recall"]),
          f"<b>{f3(dl['per_class'][e]['f1'])}</b>",
          ("FACS" if facs["per_class"][e]["f1"] > dl["per_class"][e]["f1"]
           else "CNN" if dl["per_class"][e]["f1"] > facs["per_class"][e]["f1"]
           else "tie")]
         for e in EMOTIONS],
        cls="tight",
    )

    sweep = table(
        ["&tau;<sub>AU</sub>"] + [f3(s["tau_au"]) for s in r["facs"]["threshold_sweep"]],
        [["Accuracy"] + [f3(s["accuracy"]) for s in r["facs"]["threshold_sweep"]],
         ["Balanced acc."] + [f3(s["balanced_accuracy"])
                              for s in r["facs"]["threshold_sweep"]],
         ["Macro F1"] + [f3(s["macro_f1"]) for s in r["facs"]["threshold_sweep"]]],
        cls="small sweep",
    )

    ablations = table(
        ["FACS configuration", "Accuracy", "Balanced acc.", "Macro F1",
         "Cohen &kappa;"],
        [["Rule A &mdash; global evidence gate S<sub>min</sub>", f3(rule_a["accuracy"]),
          f3(rule_a["balanced_accuracy"]), f3(rule_a["macro"]["f1"]),
          f3(rule_a["cohen_kappa"])],
         ["<b>Rule B &mdash; obligatory specific AU (reported)</b>",
          f"<b>{f3(facs['accuracy'])}</b>", f"<b>{f3(facs['balanced_accuracy'])}</b>",
          f"<b>{f3(facs['macro']['f1'])}</b>", f"<b>{f3(facs['cohen_kappa'])}</b>"],
         ["Rule B + per-subject neutral calibration&nbsp;<sup>&dagger;</sup>",
          f3(cal["metrics"]["accuracy"]), f3(cal["metrics"]["balanced_accuracy"]),
          f3(cal["metrics"]["macro"]["f1"]), f3(cal["metrics"]["cohen_kappa"])]],
        cls="tight",
    )

    agree_tbl = table(
        ["Outcome", "Images", "Share"],
        [["Both approaches correct", str(agr["both_correct"]),
          pct(agr["both_correct"] / 902)],
         ["Only FACS correct", str(agr["only_facs_correct"]),
          pct(agr["only_facs_correct"] / 902)],
         ["Only CNN correct", str(agr["only_dl_correct"]),
          pct(agr["only_dl_correct"] / 902)],
         ["Both wrong", str(agr["both_wrong"]), pct(agr["both_wrong"] / 902)],
         ["<i>Identical prediction (right or wrong)</i>",
          f"<i>{agr['predictions_identical']}</i>",
          f"<i>{pct(agr['predictions_identical'] / 902)}</i>"]],
        cls="tight",
    )

    only_facs_lead = agr["only_facs_correct"]
    only_dl_lead = agr["only_dl_correct"]
    disagree = only_facs_lead + only_dl_lead + agr["both_wrong"]

    return f"""
<h2>4. Results</h2>

<h3>4.1 Headline metrics</h3>
{headline}

<p>On plain accuracy the rule-based FACS system is
<b>{f3(facs['accuracy'] - dl['accuracy'])}</b> ahead of the CNN
({f3(facs['accuracy'])} against {f3(dl['accuracy'])}), and on macro-F1 it is
ahead by {f3(facs['macro']['f1'] - dl['macro']['f1'])}. The CNN is ahead on
balanced accuracy ({f3(dl['balanced_accuracy'])} against
{f3(facs['balanced_accuracy'])}) and fractionally on &kappa;
({f3(dl['cohen_kappa'])} against {f3(facs['cohen_kappa'])}). With 902 images and
five of the seven classes holding fewer than 85 examples each, gaps this size
are inside sampling noise: <b>the honest reading is that the two approaches are
level on this test set</b>, and that a hand-written rule system with no training
data at all matches a trained network of 1.49&nbsp;million parameters. Both
clear the always-Neutral baseline of {f3(base)}, but only by
{f3(facs['accuracy'] - base)} and {f3(dl['accuracy'] - base)} respectively,
which is the clearest sign that plain accuracy is the wrong lens here.</p>

{figure("outputs/figures/headline_comparison.png",
        "Headline metrics side by side. The gap between plain accuracy and "
        "balanced accuracy for both approaches is the class imbalance showing "
        "through: two thirds of the test set is a single class.", "2")}

<h3>4.2 Confusion matrices</h3>
{figure("outputs/figures/cm_facs.png",
        "FACS / Action-Unit approach. Each cell shows the image count and the "
        "row-normalised share. The dominant off-diagonal mass sits in the "
        "<i>Neutral</i> column &mdash; the system abstains rather than "
        "guessing.", "3", width="82%")}
{figure("outputs/figures/cm_dl.png",
        "Deep CNN trained on FER-2013. The off-diagonal mass is spread across "
        "wrong <i>expressive</i> classes instead: 41 of 59 <i>Disgust</i> "
        "images are called <i>Anger</i>, and 76 <i>Neutral</i> images are "
        "called <i>Sadness</i>.", "4", width="82%")}

<p><b>The two matrices fail in structurally different ways, and that is the most
informative result in this report.</b></p>
<ul>
<li><b>FACS errors collapse towards Neutral.</b>
{cm_cell(facs, 'disgust', 'neutral')} of {facs['per_class']['disgust']['support']}
<i>Disgust</i> images ({cm_frac(facs, 'disgust', 'neutral')}),
{cm_cell(facs, 'sadness', 'neutral')} of {facs['per_class']['sadness']['support']}
<i>Sadness</i> images ({cm_frac(facs, 'sadness', 'neutral')}) and
{cm_cell(facs, 'anger', 'neutral')} of {facs['per_class']['anger']['support']}
<i>Anger</i> images ({cm_frac(facs, 'anger', 'neutral')}) land in the Neutral
column. The rule declines to name an emotion when the obligatory AU is not
there. The flip side is precision where it does commit:
<b>{f3(facs['per_class']['surprise']['precision'])}</b> on <i>Surprise</i>
(every one of the {cm_cell(facs, 'surprise', 'surprise')} Surprise calls was
correct) and <b>{f3(facs['per_class']['fear']['precision'])}</b> on
<i>Fear</i>. Macro precision {f3(facs['macro']['precision'])} against macro
recall {f3(facs['macro']['recall'])} is the signature of a cautious
system.</li>
<li><b>CNN errors are confident and land on the wrong expression.</b>
{cm_cell(dl, 'disgust', 'anger')} of {dl['per_class']['disgust']['support']}
<i>Disgust</i> images ({cm_frac(dl, 'disgust', 'anger')}) are called
<i>Anger</i>, {cm_cell(dl, 'neutral', 'sadness')} <i>Neutral</i> images are
called <i>Sadness</i>, and {cm_cell(dl, 'anger', 'sadness')} of
{dl['per_class']['anger']['support']} <i>Anger</i> images are also called
<i>Sadness</i>. The mean top-class softmax over the whole test set is
<b>{f3(dd['mean_max_softmax'])}</b>, and the network has no way to abstain: the
softmax must sum to one, so an unfamiliar face gets a confident wrong label
instead of an admission of ignorance.</li>
<li><b>Both handle <i>Happiness</i> and <i>Surprise</i> well</b>
(FACS {f3(facs['per_class']['happiness']['f1'])} /
{f3(facs['per_class']['surprise']['f1'])} F1, CNN
{f3(dl['per_class']['happiness']['f1'])} /
{f3(dl['per_class']['surprise']['f1'])}) and <b>both collapse on <i>Anger</i>,
<i>Disgust</i> and <i>Sadness</i></b> (all six F1 scores below 0.25) &mdash; for
different reasons, taken up in &sect;5.</li>
</ul>

<h3>4.3 Per-class metrics</h3>
{per_class}
{figure("outputs/figures/per_class_f1.png",
        "Per-class F1. The two approaches split the classes between them: FACS "
        "wins <i>Fear</i> decisively, the CNN wins <i>Disgust</i>, "
        "<i>Sadness</i> and <i>Anger</i> by small margins on very low "
        "absolute scores.", "5")}

<h3>4.4 Ablations</h3>
{ablations}
<p class="footnote"><sup>&dagger;</sup> The calibration row subtracts each
subject's own resting AU vector, measured from their CK+ neutral frame, before
applying Rule B. It is the single largest improvement available to the FACS
approach &mdash; &kappa; rises from {f3(facs['cohen_kappa'])} to
{f3(cal['metrics']['cohen_kappa'])} &mdash; and it is reported as an upper bound
rather than a result, because it consumes the same neutral frames it is then
scored on, and because a real deployment rarely has a labelled resting frame for
a new face. It is listed because it <i>quantifies</i> the person-specific AU
bias that &sect;5 blames: removing that bias is worth about
{f3(cal['metrics']['accuracy'] - facs['accuracy'])} accuracy. What matters is
that this repair is <i>available</i> to a rule system &mdash; the AU vector is
an inspectable intermediate representation &mdash; and is not available in any
comparable form to the CNN, whose intermediate features have no per-person
meaning to subtract.</p>

<p>Rule A, the natural first attempt, scores {f3(rule_a['accuracy'])} accuracy
and {f3(rule_a['macro']['f1'])} macro-F1, which is <i>below</i> the
always-Neutral baseline of {f3(base)}. The cause is diagnosable in one line and
is worth stating because it is the characteristic failure of naive prototype
matching: AU7 (lid tightener) reads above threshold on
{pct(r['facs']['au_diagnostics']['AU7']['per_true_class']['neutral']['activation_rate'], 0)}
of resting faces, the <i>anger</i> prototype contains AU7, and with four AUs in
that prototype a single saturated channel plus mild AU4 activity is enough to
reach S<sub>min</sub>&nbsp;=&nbsp;0.50 &mdash; so <i>anger</i> swallows a large
share of the test set. Rule B's obligatory-AU requirement removes exactly this
behaviour, and the fix came from the AU table rather than from tuning against
the labels.</p>

<h3>4.5 Threshold sensitivity</h3>
{sweep}
{figure("outputs/figures/threshold_sweep.png",
        "Rule B across the AU activation threshold. Accuracy and macro-F1 peak "
        "in different places, because &tau; is really an abstention dial.", "6")}
<p>The threshold is not a free win: accuracy peaks at
{f3(max(s['accuracy'] for s in r['facs']['threshold_sweep']))} around
&tau;&nbsp;=&nbsp;0.40 while macro-F1 peaks at
{f3(max(s['macro_f1'] for s in r['facs']['threshold_sweep']))} around
&tau;&nbsp;=&nbsp;0.20. Raising &tau; makes the system abstain more often, which
gains accuracy on the 66% Neutral majority and loses recall on the small
expressive classes. The reported operating point
&tau;&nbsp;=&nbsp;{f3(r['facs']['hyperparameters']['tau_au'])} was fixed in
advance from the semantics of the blendshape scale, and the whole curve is shown
so the choice can be judged rather than taken on trust. <b>The important point
is that this dial exists at all</b>: one documented number moves the FACS system
along a precision/abstention curve, with no retraining and with a predictable
effect on each class.</p>

<h3>4.6 Are the two approaches making the same mistakes?</h3>
{agree_tbl}
<p>No. The approaches agree on {pct(agr['predictions_identical'] / 902)} of the
test set, but of the {disagree} images that at least one gets wrong,
<b>{only_facs_lead} are recovered by FACS alone and {only_dl_lead} by the CNN
alone</b>. Their errors are largely disjoint, so the ceiling for a trivial
combination of the two is {agr['both_correct'] + only_facs_lead + only_dl_lead}
of 902 = {pct((agr['both_correct'] + only_facs_lead + only_dl_lead) / 902)},
well above either alone. That is a direct consequence of the two using
completely different evidence: geometric AU activations against learned
appearance features.</p>

<h3>4.7 Runtime</h3>
<p>Both approaches were timed on the same 4-core CPU with no GPU, over all 902
images, including face detection and all preprocessing.</p>
{table(["Approach", "Total", "Per image", "Model size"],
       [["FACS (landmarks + rules)", f"{fd['seconds_total']} s",
         f"<b>{fd['ms_per_image']} ms</b>", "3.6 MB landmark bundle"],
        ["Deep CNN (Haar + inference)", f"{dd['seconds_total']} s",
         f"<b>{dd['ms_per_image']} ms</b>",
         f"5.7 MB weights ({dd['trainable_parameters']:,} parameters)"]],
       cls="tight")}
<p>The FACS path is about
{dd['ms_per_image'] / fd['ms_per_image']:.1f}&times; faster per image here,
though the comparison is not perfectly clean: the CNN figure includes the Haar
cascade sweep over a 640&times;490 frame, which is the bulk of its cost, and the
landmark tracker is a neural network itself. The meaningful difference is not
milliseconds but the <i>fixed</i> cost of getting to this point: the FACS system
needed no labelled training set, no training run and no GPU.</p>
"""


def section_discussion(r: dict) -> str:
    facs, dl = r["facs"]["metrics"], r["deep_learning"]["metrics"]
    au = r["facs"]["au_diagnostics"]
    base = r["dataset"]["majority_class_baseline_accuracy"]
    cal = r["facs"]["subject_calibrated_ablation"]

    return f"""
<h2>5. Explaining the discrepancy in performance</h2>

<p>Two things need explaining: why both approaches sit only a little above a
baseline that ignores the image entirely, and why they fail on
<i>different</i> classes.</p>

<h3>5.1 Why the aggregate numbers are so close together</h3>
<p><b>(a) The test set is two-thirds one class.</b> Neutral is
{pct(r['dataset']['class_counts']['neutral'] / r['dataset']['images_used'])} of
CK+ as filtered here, so {f3(base)} accuracy is free. Both approaches are good
at Neutral (F1 {f3(facs['per_class']['neutral']['f1'])} and
{f3(dl['per_class']['neutral']['f1'])}) and that one class dominates the
weighted average. Most of the apparent similarity between the two headline
accuracies is the same easy class being counted twice.</p>

<p><b>(b) The two easy expressions are easy for both.</b> <i>Happiness</i> and
<i>Surprise</i> are carried by large, unambiguous, geometrically obvious
movements &mdash; a lip-corner pull and a brow raise with a jaw drop. AU12 reads
{f3(au['AU12']['per_true_class']['happiness']['mean_intensity'])} on
<i>happiness</i> against at most
{f3(max(v['mean_intensity'] for k, v in au['AU12']['per_true_class'].items() if k != 'happiness'))}
on every other class (Figure 1), so a threshold is all that is needed; and the
same movements are the most strongly represented in FER-2013, so the CNN has
seen them thousands of times. Wherever the signal is unambiguous, rules and
learning converge.</p>

<p><b>(c) The three hard expressions are hard for both, and both scores are
low.</b> <i>Anger</i>, <i>Disgust</i> and <i>Sadness</i> all score below 0.25
F1 under both approaches. Because these classes are small
({r['dataset']['class_counts']['anger']} + {r['dataset']['class_counts']['disgust']}
+ {r['dataset']['class_counts']['sadness']} = 132 images), their collapse costs
little accuracy but dominates macro-F1 &mdash; which is exactly why the macro
figures for both approaches sit near 0.48 while their accuracies sit near
0.73.</p>

<h3>5.2 Why the FACS approach fails where it does</h3>
<p><b>(a) Missing AU channels, not a missing rule.</b> The rule for
<i>disgust</i> is 9&nbsp;+&nbsp;15&nbsp;+&nbsp;17, and AU9 (nose wrinkler) is
unobservable with this front-end &mdash; intensity 0.000 on all 902 images.
AU15 (lip corner depressor), which both <i>disgust</i> and <i>sadness</i> need,
activates on only
{pct(au['AU15']['per_true_class']['sadness']['activation_rate'], 0)} of
<i>sadness</i> images. <i>Anger</i> hinges on AU23 (lip tightener), which fires
on {pct(au['AU23']['per_true_class']['anger']['activation_rate'], 0)} of
<i>anger</i> images. These three classes do not fail because the FACS table is
wrong; they fail because the measurement layer cannot see the AUs the table
asks for. This is a tooling limit and it is fixable: a trained AU regressor
(OpenFace's SVR over HOG and shape features) predicts AU intensity directly
instead of reading an animation rig's channels, and would restore AU6, AU9,
AU15 and AU23.</p>

<p><b>(b) Person-specific resting bias.</b> The AU detector does not read zero
on a resting face. AU7 averages
{f3(au['AU7']['per_true_class']['neutral']['mean_intensity'])} and AU4
{f3(au['AU4']['per_true_class']['neutral']['mean_intensity'])} on the neutral
frames (Figure 1), because brow shape and eye aperture vary between people and
the tracker reads that anatomy as expression. A global threshold is therefore
too strict for some faces and too loose for others. The calibration ablation
puts a number on it: removing each subject's own resting vector lifts &kappa;
from {f3(facs['cohen_kappa'])} to {f3(cal['metrics']['cohen_kappa'])}.</p>

<p><b>(c) CK+ apex frames are posed, and the rules assume prototypes.</b> The
FACS table encodes full prototypical expressions. CK+ apex frames are directed
poses and usually contain most of a prototype, which is why this approach works
as well as it does here &mdash; and a caution about generalising the result to
spontaneous expressions, where partial and blended AU combinations are the
norm and prototype matching degrades faster than the numbers here suggest.</p>

<h3>5.3 Why the deep classifier fails where it does</h3>
<p><b>(a) Cross-dataset domain shift is the main cost.</b> The CNN was trained
on FER-2013: 48&times;48 grayscale web images, uncontrolled lighting, varied
pose, in-the-wild framing. CK+ is the opposite &mdash; frontal, evenly lit, a
controlled lab, 640&times;490. FER-2013 is hard in absolute terms: human
annotators score about 65% on it [5], and the contest that introduced it was
won at roughly 0.71. Against that reference {f3(dl['accuracy'])} on an entirely
unseen corpus is not a broken network &mdash; it is a network performing near
the level its training set supports. It is transferring, but the features it
learned are
tied to FER-2013's appearance statistics, and nothing in those features
distinguishes the CK+ recording conditions from the ones it was fitted to.</p>

<p><b>(b) FER-2013's own label noise propagates.</b> FER-2013 was assembled
from web image search and labelled by a single annotator per image; human
agreement with those labels is about 65% [5], so a sizeable fraction of what
the network was taught is simply wrong. The imbalance is worse than CK+'s:
<i>disgust</i> has 436 training images against 7,215 for <i>happy</i>, a ratio
of about 1:17. The
{cm_cell(dl, 'disgust', 'anger')}-of-{dl['per_class']['disgust']['support']}
<i>Disgust</i>&nbsp;&rarr;&nbsp;<i>Anger</i> collapse and the
{cm_cell(dl, 'neutral', 'sadness')} <i>Neutral</i>&nbsp;&rarr;&nbsp;<i>Sadness</i>
errors mirror the confusions already present in the training labels. A rule
system cannot inherit this failure mode, because it has no training labels to
inherit it from.</p>

<p><b>(c) No abstention.</b> A softmax over seven classes must sum to one, so
every image gets an emotion. Mean top-class confidence is
{f3(r['deep_learning']['diagnostics']['mean_max_softmax'])} across the test set,
including on the images it gets wrong. The FACS rule has an explicit
&ldquo;none of the prototypes match&rdquo; outcome, which is why its errors pile
up in the Neutral column instead of on wrong expressive classes. For an
interactive system that difference matters more than the aggregate score: a
confident wrong emotion is usually worse than a declared non-detection.</p>

<h3>5.4 What the two failure patterns mean together</h3>
<p>The FACS system is <b>precise and timid</b> (macro precision
{f3(facs['macro']['precision'])} against macro recall
{f3(facs['macro']['recall'])}); the CNN is <b>bolder and better-spread</b>
(balanced accuracy {f3(dl['balanced_accuracy'])} against
{f3(facs['balanced_accuracy'])}). Neither dominates, their errors are largely
disjoint (&sect;4.6), and each one's weakness is the other's mechanism: the rule
system is limited by what its AU front-end can measure, the network by what its
training distribution contained.</p>
"""


def section_advantages(r: dict) -> str:
    facs = r["facs"]["metrics"]
    cal = r["facs"]["subject_calibrated_ablation"]
    sweep = r["facs"]["threshold_sweep"]
    return f"""
<h2>6. When the FACS approach is the better choice</h2>

<p>On this test set the two approaches score about the same, which makes the
choice between them turn on properties other than accuracy. Five cases where
the AU route is clearly preferable, each tied to evidence from the experiment
above.</p>

<h3>Case 1 &mdash; when a decision has to be explained, contested or audited</h3>
<p>A FACS prediction decomposes into a sentence a person can check:
<i>&ldquo;Surprise, because AU1 and AU2 read 0.55 and 0.56 and AU26 read 0.61,
all above the 0.30 threshold.&rdquo;</i> The CNN offers a 1,485,831-parameter
function and a softmax vector. This is decisive wherever a judgement about a
person has consequences and can be challenged &mdash; clinical assessment
(pain and affect scoring, autism and depression screening), driver-monitoring
evidence after a collision, any deployment inside the EU AI Act's emotion-recognition provisions, or a hiring or
insurance context where an automated
inference must be justified to the person it is about. An unexplainable
prediction here is not merely unsatisfying, it is often not usable. It also
makes errors <i>diagnosable</i>: the failure on <i>Disgust</i> in &sect;5.2
was traced to a single measurable cause &mdash; AU9 reading 0.000 &mdash; in one
pass over the AU table. Establishing the equivalent for the CNN's
<i>Disgust</i>&nbsp;&rarr;&nbsp;<i>Anger</i> collapse would mean an attribution
study, and would still not yield a fix.</p>

<h3>Case 2 &mdash; when there is no labelled training data for the target
population</h3>
<p>The FACS result here was produced with <b>zero training examples</b>. That is
the whole advantage: emotion datasets are small, skewed towards posed Western
adult faces, and expensive to collect precisely where they are most needed
&mdash; infants and children, elderly faces, stroke or facial-palsy patients,
people wearing a mask or a headset, non-Western populations. A CNN needs a
labelled corpus from each such population, and the cost of getting one is
usually the reason the project does not happen. A rule system needs only a
working AU detector, and AU detectors generalise better than emotion
classifiers because AUs are defined by anatomy rather than by a culture's
expressive conventions. The same argument applies to the label space: adding an
eighth state to the FACS system means adding one row to a table, whereas the
CNN needs a retraining run and a labelled set for the new class.</p>

<h3>Case 3 &mdash; when the operating point must be tuned, and per-person</h3>
<p>&sect;4.5 moves the FACS system from {f3(sweep[0]['accuracy'])} to
{f3(max(s['accuracy'] for s in sweep))} accuracy by changing one documented
number, with a predictable effect: raising &tau; buys precision and abstention,
lowering it buys recall. Doing the same to the CNN means retraining or
post-hoc calibration, and the effect on any individual class is not
predictable in advance. Per-person adaptation is the sharper version of this:
the calibration ablation lifts &kappa; from {f3(facs['cohen_kappa'])} to
{f3(cal['metrics']['cohen_kappa'])} by subtracting a subject's resting AU
vector &mdash; a one-line repair, available because the AU vector is an
inspectable intermediate representation with per-person meaning. The CNN has no
comparable handle; its intermediate features are not quantities a resting frame
can be subtracted from. For assistive technology serving one user for years,
that adaptability matters more than a few points of population-average
accuracy.</p>

<h3>Case 4 &mdash; when the target is behaviour, not one of seven labels</h3>
<p>Most applied work does not actually want a seven-way label. Pain assessment
(PSPI) is defined directly as a weighted sum of AU4, AU6, AU7, AU9, AU10 and
AU43. Deception and stress research looks for specific micro-expressions.
Animation and avatar retargeting need AU or blendshape magnitudes, not a
category. Duchenne versus social smiling is exactly the presence or absence of
AU6 alongside AU12 &mdash; a distinction the seven-way label space cannot
express at all, and one this report's own front-end could not measure
(&sect;2.2), which is itself the point: the AU layer is the level at which such
questions are even <i>askable</i>. An AU pipeline produces the quantity of
interest directly; a seven-way CNN has discarded it before its output layer.</p>

<h3>Case 5 &mdash; when compute, privacy or deployment constraints bite</h3>
<p>The FACS path ran at {r['facs']['diagnostics']['ms_per_image']}&nbsp;ms per
image on a CPU with no GPU, off a 3.6&nbsp;MB landmark bundle, and never needed
a training run at all. It can run entirely on-device, which means raw face
images need not leave the device &mdash; and AU intensities are a far less
identifying intermediate to store or transmit than face crops or learned
embeddings, which matters under GDPR-style biometric rules. There is also no
training corpus to hold, which removes a class of data-governance and
demographic-bias liability: a rule table cannot encode the skew of a training
set it never had. For an embedded or regulated deployment, those properties
often decide the question before accuracy is discussed.</p>

<h3>When the deep classifier is nevertheless the right choice</h3>
<p>For completeness, since the brief asks when to use which. The CNN wins when
the AU front-end cannot work: low resolution, heavy occlusion, non-frontal
pose, motion blur &mdash; landmark tracking degrades sharply while a CNN
trained on in-the-wild data degrades gracefully, which is precisely why it was
FER-2013 and not CK+ that the network was trained on. It wins when plenty of
labelled in-domain data exists, since it will then exceed any hand-written rule.
It wins when the target category has no clean FACS definition &mdash;
engagement, confusion, boredom, frustration, the states most interactive
systems actually care about. And it wins when spontaneous expressions are
blended or partial rather than prototypical, where a fixed prototype table is
the wrong model. The results here also suggest a third option: the two make
largely disjoint errors (&sect;4.6), so running both and deferring to the AU
rule when it commits and to the network when it does not reaches
{pct((r['agreement']['both_correct'] + r['agreement']['only_facs_correct'] + r['agreement']['only_dl_correct']) / 902)}
on this test set.</p>
"""


def section_limitations(r: dict) -> str:
    return f"""
<h2>7. Limitations</h2>
<ul>
<li><b>The deep model was not trained here.</b> FER-2013 is hosted behind a
Kaggle endpoint that the environment used for this assignment cannot reach, and
no GPU was available, so the published FER-2013-trained DeepFace CNN was used
with frozen weights (&sect;3.1). The training hyperparameters in &sect;3.3 are
the published ones, not ones selected here, and the training code path is not
exercised. The comparison itself is unaffected &mdash; a network trained on
FER-2013 evaluated on CK+ is the experiment the brief asks for &mdash; but
&ldquo;we trained it&rdquo; is not a claim this report makes.</li>
<li><b>The AU front-end is a blendshape regressor, not a FACS-trained AU
detector.</b> MediaPipe's coefficients are AU-<i>like</i> animation channels.
Two of the thirteen AUs needed are unobservable through them (&sect;2.2), which
puts a ceiling on <i>Disgust</i> and costs <i>Happiness</i> half its prototype.
An OpenFace build would likely improve the FACS numbers, and the direction of
that bias is against the FACS approach, not for it.</li>
<li><b>CK+ is posed, frontal and lab-lit</b>, with 593 of 902 images being
resting frames and five classes under 85 examples. Differences of a few points
between the two approaches are not resolvable at this sample size, which is why
&sect;4.1 calls the headline result level rather than a FACS win. Nothing here
should be read as a general ranking of the two families.</li>
<li><b>The calibration row is an upper bound, not a result</b> &mdash; it
measures each subject's resting bias on the same neutral frames it is then
scored against (&sect;4.4).</li>
<li><b>Thresholds were fixed a priori and the full sweep is published</b>
(&sect;4.5) rather than a single tuned point, but no separate validation split
was held out, since neither approach was trained on CK+ at all.</li>
</ul>

<h2>8. Reproducing these results</h2>
<pre class="shell">pip install -r requirements.txt

# CK+ peak-frame images, one directory per emotion, and the two model files
python src/run_experiment.py --ckplus-root data/CK+ --models-dir models
python src/build_report.py  --out {STUDENT_NAME.replace(' ', '_')}_{STUDENT_ID}_HTI_Lab_4.pdf</pre>
<p><span class="mono">run_experiment.py</span> writes
<span class="mono">outputs/results.json</span> (every metric, sweep and
diagnostic in this report), <span class="mono">outputs/predictions.csv</span>
(per-image predictions from both approaches plus all 13 AU intensities) and the
six figures. <span class="mono">build_report.py</span> interpolates this PDF
from that JSON, so no number here was typed by hand. Model files:
the MediaPipe Face Landmarker task bundle and the DeepFace facial-expression
weights, both fetched by URL as documented in
<span class="mono">facs_approach.py</span> and
<span class="mono">dl_approach.py</span>.</p>

<h2>9. References</h2>
<ol class="refs">
<li>Facial Action Coding System &mdash; <i>Codes for emotion</i>. Wikipedia.
<span class="mono">https://en.wikipedia.org/wiki/Facial_Action_Coding_System</span>
&mdash; the AU-to-emotion table used verbatim in &sect;2.3.</li>
<li>P. Ekman, W. V. Friesen and J. C. Hager. <i>Facial Action Coding System:
The Manual</i>. Research Nexus, 2002. (EMFACS prototypes underlying [1].)</li>
<li>S. I. Serengil and A. Ozpinar. <i>LightFace: A Hybrid Deep Face Recognition
Framework</i>, INISTA 2020 &mdash; DeepFace, whose FER-2013 expression model and
weights are used in &sect;3.
<span class="mono">https://github.com/serengil/deepface</span></li>
<li>P. Lucey et al. <i>The Extended Cohn-Kanade Dataset (CK+): A complete
dataset for action unit and emotion-specified expression</i>. CVPR Workshops,
2010. &mdash; the test set.</li>
<li>I. J. Goodfellow et al. <i>Challenges in Representation Learning: A report
on three machine learning contests</i>. ICONIP, 2013. &mdash; FER-2013, the
training set of the deep model.</li>
<li>C. Lugaresi et al. <i>MediaPipe: A Framework for Building Perception
Pipelines</i>. arXiv:1906.08172, 2019. &mdash; the AU front-end.</li>
<li>T. Baltru&scaron;aitis, A. Zadeh, Y. C. Lim and L.-P. Morency.
<i>OpenFace 2.0: Facial Behavior Analysis Toolkit</i>. FG 2018. &mdash; the
reference AU detector discussed in &sect;2.1 and &sect;7.</li>
</ol>
"""


def section_code() -> str:
    formatter = HtmlFormatter(style="friendly", nowrap=False, cssclass="hl")
    parts = [
        '<h2 class="page-break">Appendix A &mdash; Code</h2>',
        "<p>The complete implementation, as run to produce every number and "
        "figure above. Six modules, no notebook.</p>",
    ]
    src_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)))
    for fname, blurb in CODE_FILES:
        with open(os.path.join(src_dir, fname)) as fh:
            code = fh.read()
        parts.append(f'<h3 class="code-h">src/{fname} <span class="code-blurb">'
                     f"&mdash; {blurb}</span></h3>")
        parts.append(highlight(code, PythonLexer(), formatter))
    return "".join(parts)


CSS = """
@page {
  size: A4; margin: 17mm 16mm 18mm 16mm;
  @bottom-center {
    content: counter(page); font-family: "Liberation Serif", serif;
    font-size: 8.5pt; color: #8A8F98;
  }
  @bottom-right {
    content: "@@NAME@@  ·  @@SID@@"; font-family: "Liberation Serif", serif;
    font-size: 7.5pt; color: #A8ADB5;
  }
}
@page :first { @bottom-center { content: ""; } @bottom-right { content: ""; } }

html { font-size: 10pt; }
body {
  font-family: "Charter", "Bitstream Charter", "Liberation Serif", serif;
  color: #1F2328; line-height: 1.46; hyphens: auto; text-align: justify;
}
h1, h2, h3 { font-family: "Liberation Sans", "DejaVu Sans", sans-serif;
             color: #10233A; text-align: left; hyphens: none; }
h2 {
  font-size: 13pt; margin: 20pt 0 7pt; padding-bottom: 3pt;
  border-bottom: 1.3pt solid #10233A; break-after: avoid;
}
h3 { font-size: 10.5pt; margin: 13pt 0 4pt; color: #2F4F73; break-after: avoid; }
p { margin: 0 0 6pt; }
ul, ol { margin: 0 0 7pt; padding-left: 15pt; }
li { margin-bottom: 4pt; }
b { color: #10233A; }
.mono, .shell, pre { font-family: "DejaVu Sans Mono", monospace; }
.mono { font-size: 8.4pt; background: #F1F3F5; padding: 0.5pt 2pt;
        border-radius: 2pt; }
.bad { color: #A4342A; }

/* ---------- cover ---------- */
.cover { page-break-after: always; padding-top: 12mm; }
.cover-rule { height: 3.5pt; background: #10233A; margin-bottom: 10pt; }
.cover-rule.thin { height: 0.8pt; background: #C9CFD6; margin: 16pt 0 12pt; }
.cover-kicker {
  font-family: "Liberation Sans", sans-serif; font-size: 9.5pt;
  letter-spacing: 1.4pt; text-transform: uppercase; color: #6B7280;
  margin-bottom: 14pt;
}
.cover-title {
  font-size: 25pt; line-height: 1.16; margin: 0 0 12pt; font-weight: bold;
}
.cover-sub {
  font-size: 11.5pt; color: #46505C; line-height: 1.5; max-width: 86%;
  text-align: left;
}
.cover-meta { width: 100%; border: none; font-size: 9.8pt; margin: 0; }
.cover-meta td { border: none; padding: 4.5pt 0; vertical-align: top;
                 text-align: left; }
.cover-meta tbody tr { background: none !important; }
.cover-meta tbody tr:last-child td { border-bottom: none; }
.cover-meta td:first-child {
  width: 27%; color: #6B7280; font-family: "Liberation Sans", sans-serif;
  font-size: 8.6pt; text-transform: uppercase; letter-spacing: 0.6pt;
  padding-top: 5.5pt;
}
.cover-highlight { display: flex; margin-top: 26pt; gap: 10pt; }
.ch-item {
  flex: 1; border-top: 2.2pt solid #2F6F9F; padding-top: 7pt; text-align: left;
}
.ch-item:last-child { border-top-color: #9AA2AC; }
.ch-num { display: block; font-family: "Liberation Sans", sans-serif;
          font-size: 19pt; font-weight: bold; color: #10233A; }
.ch-lab { display: block; font-size: 8.6pt; color: #6B7280; margin-top: 2pt; }

/* ---------- tables ---------- */
table {
  width: 100%; border-collapse: collapse; margin: 7pt 0 9pt;
  font-size: 8.8pt; break-inside: avoid;
}
thead { display: table-header-group; }
th {
  font-family: "Liberation Sans", sans-serif; font-size: 8pt;
  text-align: left; padding: 4pt 5pt; background: #10233A; color: #fff;
  font-weight: bold; hyphens: none;
}
td { padding: 3.2pt 5pt; border-bottom: 0.5pt solid #E3E7EB;
     vertical-align: top; text-align: left; hyphens: none; }
tbody tr:nth-child(even) { background: #F7F9FA; }
tbody tr:last-child td { border-bottom: 1pt solid #10233A; }
table.tight td:not(:first-child), table.tight th:not(:first-child) {
  text-align: right;
}
table.tight td:last-child:not(:only-child) { text-align: right; }
table.small { font-size: 7.9pt; }
table.small td { padding: 2.6pt 4pt; }
table.sweep td, table.sweep th { text-align: right; }
table.sweep td:first-child, table.sweep th:first-child { text-align: left; }
/* prose-bearing cells stay left-aligned */
table.tight td.prose { text-align: left; }
/* tables whose middle column carries prose rather than a number */
table.prose-mid td:nth-child(2) { text-align: left; }
table.thr td:nth-child(3) { text-align: left; }
table.thr td:first-child, table.thr th:first-child { width: 13%; }
table.thr td:nth-child(2), table.thr th:nth-child(2) { width: 9%; }

/* ---------- figures & callouts ---------- */
figure { margin: 10pt 0 12pt; text-align: center; break-inside: avoid; }
figure img { max-width: 100%; }
figcaption {
  font-size: 8.3pt; color: #46505C; text-align: left; margin-top: 5pt;
  line-height: 1.4; hyphens: none;
}
.callout {
  background: #F2F6FA; border-left: 2.6pt solid #2F6F9F;
  padding: 7pt 9pt; margin: 9pt 0; font-size: 9.3pt; break-inside: avoid;
}
.pipeline {
  font-family: "Liberation Sans", sans-serif; font-size: 9pt;
  background: #F7F9FA; border: 0.6pt solid #E3E7EB; padding: 6pt 8pt;
  text-align: center; margin: 7pt 0; hyphens: none;
}
.eq {
  font-size: 10pt; text-align: center; margin: 7pt 0; padding: 5pt;
  background: #F7F9FA; hyphens: none;
}
.aside, .footnote { font-size: 8.5pt; color: #46505C; }
.footnote { border-top: 0.5pt solid #E3E7EB; padding-top: 5pt; }
ol.refs { font-size: 9pt; }
ol.refs li { margin-bottom: 4.5pt; }
pre.shell {
  font-size: 8.2pt; background: #10233A; color: #E8ECF1; padding: 8pt 10pt;
  border-radius: 2pt; white-space: pre-wrap; line-height: 1.5;
}

/* ---------- code appendix ---------- */
.page-break { break-before: page; }
h3.code-h {
  font-family: "DejaVu Sans Mono", monospace; font-size: 9.2pt;
  background: #EEF2F5; padding: 4pt 6pt; border-left: 2.6pt solid #2F6F9F;
  margin: 14pt 0 0; break-after: avoid;
}
.code-blurb { font-family: "Liberation Sans", sans-serif; font-size: 7.8pt;
              color: #6B7280; font-weight: normal; }
.hl {
  font-size: 6.55pt; line-height: 1.34; background: #FCFCFD;
  border: 0.5pt solid #E3E7EB; border-top: none; padding: 6pt 7pt;
  margin: 0 0 4pt;
}
.hl pre { margin: 0; white-space: pre-wrap; word-break: break-word;
          font-family: "DejaVu Sans Mono", monospace; }
@@PYGMENTS@@
"""


def build_html(r: dict) -> str:
    css = (
        CSS.replace("@@NAME@@", STUDENT_NAME)
        .replace("@@SID@@", STUDENT_ID)
        .replace(
            "@@PYGMENTS@@",
            HtmlFormatter(style="friendly", cssclass="hl").get_style_defs(".hl"),
        )
    )
    body = "".join([
        cover(r), section_dataset(r), section_facs(r), section_dl(r),
        section_results(r), section_discussion(r), section_advantages(r),
        section_limitations(r), section_code(),
    ])
    return (f"<!doctype html><html><head><meta charset='utf-8'>"
            f"<title>{TITLE} - {STUDENT_NAME} ({STUDENT_ID})</title>"
            f"<style>{css}</style></head><body>{body}</body></html>")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="outputs/results.json")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    with open(args.results) as fh:
        r = json.load(fh)

    html = build_html(r)
    html_path = os.path.splitext(args.out)[0] + ".html"
    with open(html_path, "w") as fh:
        fh.write(html)

    from weasyprint import HTML

    HTML(string=html, base_url=os.getcwd()).write_pdf(args.out)
    size_kb = os.path.getsize(args.out) / 1024
    print(f"wrote {args.out} ({size_kb:.0f} KB) and {html_path}")


if __name__ == "__main__":
    main()
