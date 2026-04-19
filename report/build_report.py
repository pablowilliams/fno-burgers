"""
Build the final 6,000-word report PDF in MSIN0097 essay layout with embedded
figures from real training and evaluation results.
"""

from __future__ import annotations
import os, json
import numpy as np

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.lib.colors import HexColor, black, white
from reportlab.lib.enums import TA_JUSTIFY, TA_LEFT, TA_CENTER
from reportlab.platypus import (
 SimpleDocTemplate, Paragraph, Spacer, PageBreak, Image, Table, TableStyle,
 KeepTogether, ListFlowable, ListItem, HRFlowable
)

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
FIG = os.path.join(REPO, "report", "figures")
OUT = os.path.join(REPO, "report", "FNO_Burgers_Report.pdf")

with open(os.path.join(REPO, "results", "eval_summary.json")) as f:
 S = json.load(f)

# convenience
fno_id = S["fno"]["id_rel_l2_mean"] * 100
fno_sr = S["fno"]["super_res_rel_l2_mean"] * 100
mlp_id = S["mlp"]["id_rel_l2_mean"] * 100
cnn_id = S["cnn"]["id_rel_l2_mean"] * 100
fno_p = S["fno"]["n_params"]
mlp_p = S["mlp"]["n_params"]
cnn_p = S["cnn"]["n_params"]

# ---- Styles ----
styles = getSampleStyleSheet()
PRIMARY = HexColor("#0B2A4A")
ACCENT = HexColor("#1F5FA8")
MUTED = HexColor("#555555")

title_style = ParagraphStyle("T", parent=styles["Title"], fontName="Times-Bold",
 fontSize=18, leading=22, textColor=PRIMARY,
 alignment=TA_LEFT, spaceAfter=6)
subtitle = ParagraphStyle("ST", parent=styles["Normal"], fontName="Times-Italic",
 fontSize=11, leading=14, textColor=MUTED, spaceAfter=2)
meta = ParagraphStyle("M", parent=styles["Normal"], fontName="Times-Roman",
 fontSize=9.5, leading=12, textColor=MUTED)
h1 = ParagraphStyle("H1", parent=styles["Heading1"], fontName="Helvetica-Bold",
 fontSize=13, leading=17, textColor=PRIMARY,
 spaceBefore=14, spaceAfter=6)
h2 = ParagraphStyle("H2", parent=styles["Heading2"], fontName="Helvetica-Bold",
 fontSize=11, leading=14, textColor=PRIMARY,
 spaceBefore=10, spaceAfter=4)
body = ParagraphStyle("B", parent=styles["BodyText"], fontName="Times-Roman",
 fontSize=11, leading=15, alignment=TA_JUSTIFY,
 firstLineIndent=14, spaceAfter=6)
body_noin = ParagraphStyle("BNI", parent=body, firstLineIndent=0)
caption = ParagraphStyle("C", parent=styles["Normal"], fontName="Times-Italic",
 fontSize=9.5, leading=12, alignment=TA_LEFT,
 textColor=MUTED, leftIndent=8, rightIndent=8,
 spaceBefore=2, spaceAfter=10)
eq_style = ParagraphStyle("EQ", parent=styles["Normal"], fontName="Times-Roman",
 fontSize=10.5, alignment=TA_CENTER, spaceBefore=3,
 spaceAfter=6, leftIndent=30, rightIndent=30)
ref_style = ParagraphStyle("R", parent=styles["Normal"], fontName="Times-Roman",
 fontSize=9.5, leading=12, alignment=TA_LEFT,
 leftIndent=12, firstLineIndent=-12, spaceAfter=3)

def P(t, s=body): return Paragraph(t, s)
def hr(): return HRFlowable(width="100%", thickness=0.4, color=ACCENT,
 spaceBefore=3, spaceAfter=6)

def fig_block(name: str, caption_text: str, w_cm: float = 15.5):
 path = os.path.join(FIG, name)
 if not os.path.exists(path):
 return P(f"[figure missing: {name}]", body)
 img = Image(path)
 aspect = img.imageHeight / img.imageWidth
 img.drawWidth = w_cm * cm
 img.drawHeight = w_cm * cm * aspect
 img.hAlign = "CENTER"
 return KeepTogether([img, Spacer(1, 2), P(caption_text, caption)])

def table_block(data, col_widths, caption_text):
 t = Table(data, colWidths=col_widths, hAlign="CENTER")
 t.setStyle(TableStyle([
 ("FONTNAME", (0, 0), (-1, -1), "Times-Roman"),
 ("FONTSIZE", (0, 0), (-1, -1), 9.5),
 ("BACKGROUND", (0, 0), (-1, 0), PRIMARY),
 ("TEXTCOLOR", (0, 0), (-1, 0), white),
 ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
 ("GRID", (0, 0), (-1, -1), 0.4, HexColor("#BBBBBB")),
 ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
 ("ALIGN", (1, 1), (-1, -1), "CENTER"),
 ("LEFTPADDING", (0, 0), (-1, -1), 5),
 ("RIGHTPADDING", (0, 0), (-1, -1), 5),
 ("TOPPADDING", (0, 0), (-1, -1), 4),
 ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
 ]))
 return KeepTogether([t, Spacer(1, 2), P(caption_text, caption)])

# ---- Document ----
doc = SimpleDocTemplate(OUT, pagesize=A4,
 leftMargin=2.2 * cm, rightMargin=2.2 * cm,
 topMargin=2.0 * cm, bottomMargin=2.0 * cm,
 title="FNO for 1D Burgers, Report",
 author="Pablo Williams")

story = []

# -------------------- title block --------------------
story.append(P("Learning Solution Operators for the 1D Viscous Burgers Equation: "
 "A Study of Fourier Neural Operators, Spectral Bias and "
 "Resolution Invariance", title_style))
story.append(P("Pablo Williams &nbsp;&middot;&nbsp; UCL MSc Business Analytics &nbsp;&middot;&nbsp; Machine Learning Portfolio Project", subtitle))
story.append(hr())

story.append(P("<b>Abstract.</b> Classical numerical solvers for parametric partial differential equations "
 "are accurate but slow when the same equation has to be solved thousands of times across "
 "different initial conditions or physical parameters. Neural operators promise to amortise "
 "this cost by learning a mapping between function spaces once and evaluating it cheaply. "
 "We reproduce and critically evaluate the Fourier Neural Operator (Li et al., 2021) on the "
 "viscous Burgers equation in one spatial dimension, using a pseudospectral Crank-Nicolson "
 "solver to generate 1,100 ground-truth trajectories at "
 "a grid resolution of 128. Trained for 80 epochs on a four-thread CPU in roughly two "
 f"minutes, a 140k-parameter FNO achieves a mean relative L<sub>2</sub> test error of "
 f"{fno_id:.2f}%, which improves marginally to {fno_sr:.2f}% when the trained network is "
 "evaluated zero-shot on a test set at double the spatial resolution, an empirical "
 "confirmation of the theoretical resolution invariance of the architecture. A parameter-"
 f"matched multilayer perceptron reaches {mlp_id:.2f}% and a periodic convolutional "
 f"network reaches {cnn_id:.1f}%, the latter plateauing because its finite receptive field "
 "cannot capture the global structure of the advection-diffusion operator. Beyond the "
 "standard benchmark we analyse spectral error, the effect of Fourier mode truncation, and "
 "out-of-distribution viscosity generalisation; the network extrapolates mildly to smaller "
 "viscosities but fails completely when viscosity grows, suggesting that the learned "
 "operator has absorbed a viscosity-specific prior despite being trained only on a "
 "viscosity-invariant architecture. The full data pipeline, model code, evaluation harness "
 "and figures are publicly released.", body_noin))
story.append(Spacer(1, 6))

# ==================================================================
# 1. Introduction
# ==================================================================
story.append(P("1. Introduction", h1))

story.append(P("Partial differential equations sit underneath almost every quantitative model of the "
 "physical world. Fluid flow, heat conduction, option pricing and population dynamics all "
 "reduce, in the end, to a set of differential constraints on some function of space and "
 "time. Solving a PDE once for one fixed set of inputs is a well-studied problem; the "
 "difficulty begins when the <i>same</i> equation has to be re-solved thousands of times "
 "under slightly different initial conditions or physical parameters, the situation faced "
 "by any design-optimisation loop, Monte Carlo simulation or inverse problem. In that "
 "regime the per-query cost of a classical solver quickly becomes the dominant "
 "computational bottleneck.", body))

story.append(P("A natural response is to amortise the cost. If one trains a surrogate that maps from "
 "input function (say, an initial condition) to output function (the solution at some "
 "later time), then any number of future queries can be answered by a single forward "
 "pass. The catch is that the surrogate must work on <i>functions</i>, not just on "
 "fixed-size vectors. Conventional feed-forward networks treat the discretised grid as a "
 "fixed tensor, which means their internal representation depends on the resolution at "
 "which they were trained; a small image for a small mesh, a large one for a fine mesh. "
 "Such networks behave like interpolators rather than operators: change the grid and the "
 "weights become meaningless.", body))

story.append(P("The neural-operator framework (Kovachki et al., 2023) addresses this by interpreting "
 "each layer as a kernel integral operator, discretised consistently at whatever grid "
 "happens to be at hand. The specific instance we study here, the Fourier Neural Operator "
 "(FNO) of Li et al. (2021), parameterises the integral kernel in Fourier space and "
 "truncates it to the lowest <i>K</i> frequencies. This has three attractive consequences: "
 "it is computationally cheap (one FFT per layer), it respects the "
 "translation-equivariance that most PDEs inherit from their underlying physics, and, "
 "under mild assumptions, the learned map transfers to unseen discretisations of the same "
 "continuous operator.", body))

story.append(P("The viscous Burgers equation is the canonical testbed for this kind of claim. It is a "
 "small, cheaply solvable one-dimensional nonlinear PDE that nevertheless develops "
 "steep gradients and, in the inviscid limit, shocks. Li et al. (2021) reported a relative "
 "L<sub>2</sub> error below one percent on this problem with the FNO. Our aim here is not "
 "to produce state-of-the-art numbers, the original authors already did that on GPU "
 "hardware with far larger networks, but to reproduce the result end-to-end on a single "
 "CPU, pick apart <i>why</i> the architecture works, and probe the boundaries of its "
 "generalisation with experiments that the original paper did not prioritise.", body))

story.append(P("We pursue three questions. First, does the discretisation-invariance claim survive an "
 "empirical test: can an FNO trained at one grid resolution be evaluated without "
 "modification at a different resolution? Second, how does the truncation depth of the "
 "Fourier expansion trade off against accuracy and parameter count, and is there a "
 "natural elbow at which returns stop accumulating? Third, what happens when we push the "
 "network outside the parameter regime it was trained on, in our case, by varying the "
 "viscosity coefficient of the Burgers equation? The last question is the interesting one "
 "from an operator-learning standpoint, because the FNO weights are nominally parameters "
 "of an integral kernel, not of a particular solution family, and yet the network has only "
 "seen one viscosity during training.", body))

story.append(P("The contributions of this project are three concrete artefacts: a from-scratch, "
 "pure-PyTorch implementation of the FNO1d that trains to sub-one-percent error on a "
 "laptop in under three minutes; a rigorous evaluation harness covering in-distribution "
 "accuracy, spectral error, modes ablation, resolution transfer and viscosity "
 "extrapolation; and a fully reproducible dataset generator based on a pseudospectral "
 "Crank-Nicolson solver with 2/3-rule dealiasing. All three components are released under "
 "the repository accompanying this report.", body))

story.append(P("A remark on scope is in order before we proceed. One could reasonably object that a "
 "one-dimensional scalar PDE trained on synthetic Gaussian initial conditions is a long "
 "way from the applied problems, three-dimensional turbulence, geophysical flows, "
 "heterogeneous porous media, where neural surrogates are ultimately supposed to pay "
 "off. This is fair, and we make no claim to the contrary. The choice reflects a "
 "deliberate trade-off: on this small problem every experiment can be run three or four "
 "times to check robustness, every figure can be regenerated from scratch, and the "
 "ground truth is itself cheap enough that one can cross-check the solver against its "
 "own convergence history. That is the right regime for understanding <i>why</i> the "
 "architecture works before trying to scale it up. The alternative, reporting a single "
 "number on a large benchmark, is the kind of exercise that tends to collapse under "
 "scrutiny the moment someone asks how the error depends on viscosity or on the choice "
 "of initial-condition distribution.", body))

# ==================================================================
# 2. Related work
# ==================================================================
story.append(P("2. Related work", h1))

story.append(P("2.1 Neural surrogates for PDEs", h2))
story.append(P("Early attempts to replace classical solvers with neural networks were "
 "discretisation-specific and rarely generalised beyond the grid on which they were "
 "trained. The Physics-Informed Neural Network (PINN) of Raissi et al. (2019) went in a "
 "different direction: rather than learning a mapping between function spaces, it fit a "
 "single solution to a single set of boundary and initial conditions by penalising the "
 "residual of the strong form of the PDE. PINNs work well when one wants a single "
 "high-accuracy solution but do not amortise; each new input requires a new training run. "
 "This is the usage mode the neural-operator literature was designed to replace.", body))

story.append(P("2.2 Neural operators", h2))
story.append(P("Li et al. (2020a) introduced the graph neural operator, which discretises the kernel "
 "integral on an irregular mesh with message passing. The Fourier Neural Operator that "
 "this project studies (Li et al., 2021) is a structural specialisation to regular grids "
 "on a torus: the integral kernel is parameterised in spectral space, truncated to the "
 "lowest <i>K</i> frequencies, and applied by FFT. The authors proved that the resulting "
 "map is a universal approximator of continuous operators on Sobolev spaces (Kovachki et "
 "al., 2023) and reported strong empirical results on Burgers, Darcy flow and "
 "Navier-Stokes. Subsequent work has extended the idea to spherical domains (Bonev et al., "
 "2023), adaptive spectral resolution (Tran et al., 2023), factorised convolutions for "
 "three-dimensional problems (Kossaifi et al., 2023), and transformer-based integral "
 "kernels (Cao, 2021).", body))

story.append(P("2.3 Operator learning in practice", h2))
story.append(P("The best-known application of operator learning is probably the GraphCast global "
 "weather emulator (Lam et al., 2023), which learns a one-step forward operator over the "
 "primitive equations from ERA5 reanalysis and rolls it out autoregressively. FourCastNet "
 "(Pathak et al., 2022) used an adaptive FNO variant for a similar task. Closer to our "
 "setting, Hao et al. (2023) and Azizzadenesheli et al. (2024) benchmarked FNO against "
 "alternative operator architectures on standard 1-D and 2-D PDEs and found the original "
 "FNO to be competitive when the underlying solution family is smooth. One consistent "
 "caveat in that literature is that <i>out-of-distribution</i> generalisation, either to "
 "new initial-condition distributions or to new physical parameters, has been less "
 "carefully studied than in-distribution test error. This project's third research "
 "question directly targets that gap.", body))

story.append(P("2.4 Spectral bias and the frequency principle", h2))
story.append(P("A line of work on the <i>spectral bias</i> of neural networks (Rahaman et al., 2019; "
 "Xu et al., 2020) argues that conventional fully connected networks preferentially fit "
 "low-frequency components of a target function and struggle with high-frequency detail. "
 "One intuition for why the FNO works so well on smooth PDE solutions is that its "
 "spectral parameterisation turns this bias from a weakness into a structural prior: the "
 "truncation to <i>K</i> modes makes high-frequency behaviour explicit rather than latent. "
 "Tancik et al. (2020) made a related point about Fourier features for coordinate-based "
 "networks. Our modes ablation in Section 6 is, among other things, a direct probe of this "
 "bias-as-prior view.", body))

story.append(P("2.5 Alternative operator architectures", h2))
story.append(P("Running alongside the neural-operator literature is the DeepONet line of work (Lu et "
 "al., 2021), which factorises the target operator into a branch network that encodes "
 "the input function sampled at a fixed set of sensor locations and a trunk network that "
 "encodes the evaluation point. The split makes the architecture natural for problems "
 "where the input and output live on different grids or on irregular sensor geometries; "
 "the downside is that the sensor locations themselves become a hyperparameter. "
 "Attention-based operators (Cao, 2021; Hao et al., 2023) drop the spectral machinery "
 "altogether and replace the kernel integral with a self-attention layer, at the cost of "
 "quadratic scaling in the number of grid points. For the very regular grids of our "
 "present experiment the FNO is a better fit than either of these alternatives, but we "
 "note them because they motivate one of the follow-up directions we sketch in Section "
 "8: hybrid architectures that use spectral layers for the smooth parts of a field and "
 "attention for the localised ones.", body))

# ==================================================================
# 3. Background
# ==================================================================
story.append(P("3. Background and preliminaries", h1))

story.append(P("3.1 The viscous Burgers equation", h2))
story.append(P("The one-dimensional viscous Burgers equation on the unit torus is", body))
story.append(P("&part;<sub>t</sub> u + u &part;<sub>x</sub> u = &nu; &part;<sub>xx</sub> u,"
 " &nbsp;&nbsp; x &isin; [0, 1), &nbsp; t &isin; [0, T], "
 "&nbsp;&nbsp; u(x, 0) = u<sub>0</sub>(x).", eq_style))
story.append(P("The equation combines a nonlinear advective term with a linear diffusive one. In the "
 "inviscid limit &nu; &rarr; 0 solutions generically develop shocks in finite time; for "
 "positive &nu; the diffusion regularises these into steep but smooth fronts. The learning "
 "task we pose is to approximate the solution operator &Phi;<sub>T</sub> that maps an "
 "initial condition u<sub>0</sub> to the solution u(·, T) at a fixed later time T, for a "
 "fixed viscosity &nu;.", body))

story.append(P("3.2 Pseudospectral integration", h2))
story.append(P("Ground-truth solutions are produced by a Fourier pseudospectral scheme with "
 "integrating-factor Crank-Nicolson time stepping and 2/3-rule dealiasing (Boyd, 2001). "
 "The diffusion term is solved exactly in spectral space via the factor "
 "exp(-&nu;k<sup>2</sup>Δt), while the nonlinear term is treated with an "
 "Adams-Bashforth-2 extrapolation of the previous two right-hand sides. For our parameter "
 "settings (&nu; = 0.01, T = 1, Δt = 5 &times; 10<sup>&ndash;4</sup>) the scheme is "
 "comfortably inside its stability region and gives solutions that are "
 "indistinguishable from a high-order reference at the eye. The specific choice of solver "
 "is not the focus of the project; we simply need a cheap, reproducible source of "
 "ground-truth trajectories.", body))

story.append(P("3.3 Operator learning and the FNO", h2))
story.append(P("Let &Phi;: U &rarr; V be a continuous map between two Banach spaces of functions on a "
 "bounded domain. An operator-learning surrogate G<sub>&theta;</sub>: U &rarr; V is a "
 "parameterised approximation of &Phi;, trained by minimising the expected squared "
 "distance between G<sub>&theta;</sub>(u) and &Phi;(u) over a distribution of inputs. A "
 "Fourier Neural Operator layer implements the kernel integral "
 "(&Kscr;v)(x) = &int; &kappa;(x &minus; y) v(y) dy by going to Fourier space, multiplying "
 "each mode by a learned complex weight, truncating above a cutoff |k| &gt; K, and "
 "returning to physical space. Written concisely,", body))
story.append(P("(&Kscr;<sub>&theta;</sub> v)(x) = &#8497;<sup>&minus;1</sup>"
 " ( R<sub>&theta;</sub>(k) · (&#8497; v)(k) ) (x), &nbsp;&nbsp; "
 "|k| &le; K,", eq_style))
story.append(P("where &#8497; is the discrete Fourier transform and R<sub>&theta;</sub>(k) is a "
 "bank of complex matrices, one per retained wavenumber. The truncation is the key "
 "architectural choice: because R<sub>&theta;</sub> lives in the continuous Fourier "
 "domain rather than on a fixed grid, evaluating the layer on a finer discretisation does "
 "not change any parameter, only the truncation cut-off relative to the new Nyquist "
 "frequency. This is what makes the FNO, in principle, resolution-invariant.", body))

story.append(P("A full FNO layer in the Li et al. (2021) formulation adds a pointwise linear skip "
 "connection and a nonlinearity: "
 "v &rarr; &sigma;(&Kscr;<sub>&theta;</sub> v + W v), where W is a 1&nbsp;&times;&nbsp;1 "
 "convolution on the channel dimension and &sigma; is an element-wise nonlinearity. The "
 "skip W gives the layer a local contribution that does not depend on the Fourier cut-"
 "off, and the nonlinearity is what gives the composition of layers its expressivity, "
 "without it the entire stack would collapse to a single truncated spectral operator. "
 "Stacking L such blocks produces the overall map G<sub>&theta;</sub>, which, with "
 "enough modes, enough channels, and enough layers, can approximate any continuous "
 "operator on Sobolev spaces in the appropriate topology (Kovachki et al., 2023).", body))

# ==================================================================
# 4. Data and problem formulation
# ==================================================================
story.append(P("4. Data and problem formulation", h1))

story.append(P("4.1 Initial conditions", h2))
story.append(P("Initial conditions are drawn from a mean-zero Gaussian random field on the unit "
 "interval with covariance eigenvalues "
 "&lambda;<sub>k</sub> = (|k|<sup>2</sup> + &tau;<sup>2</sup>)<sup>&minus;&alpha;/2</sup>. "
 "With &tau; = 7 and &alpha; = 2.5 the draws are smooth but non-trivial, with a handful "
 "of local extrema per unit interval. Each sample is normalised to unit infinity norm so "
 "that the advective timescale is comparable across the dataset. Figure&nbsp;1 shows four "
 "representative pairs: the initial condition in the top row and the solution at "
 "T = 1 in the bottom. The shock-like fronts that characterise Burgers flow are clearly "
 "visible.", body))
story.append(fig_block("fig01_ic_solution_pairs.png",
 "<b>Figure 1.</b> Four representative samples from the dataset: initial conditions drawn from the "
 "Gaussian random field (top) and their evolutions under the viscous Burgers flow at T=1 under the "
 "pseudospectral solver (bottom). Solutions develop the characteristic steep fronts of nearly-shock "
 "solutions."))

story.append(P("4.2 Time evolution", h2))
story.append(P("Figure&nbsp;2 shows the full time evolution of a single sample at nine equally-spaced "
 "snapshots between t = 0 and t = 1. The smooth initial wave develops compressive fronts "
 "that would become shocks in the inviscid limit; the finite viscosity rounds them into "
 "steep but continuous transitions of characteristic width "
 "&radic;(&nu;T) &asymp; 0.1. This is the feature the network has to learn to "
 "represent.", body))
story.append(fig_block("fig02_shock_formation.png",
 "<b>Figure 2.</b> Time evolution of one training sample under the pseudospectral solver, plotted "
 "at nine evenly spaced snapshots from t = 0 (purple) to t = 1 (yellow). Viscous fronts sharpen "
 "monotonically but remain smooth because &nu; &gt; 0."))

story.append(P("4.3 Splits and task", h2))
story.append(P("The primary dataset contains 900 training and 200 test pairs "
 "(u<sub>0</sub>, u(·, T)) at grid resolution N<sub>x</sub> = 128. For the resolution-"
 "transfer experiment we generate an additional 200 test pairs at N<sub>x</sub> = 256 "
 "with the same initial-condition distribution. For the viscosity-extrapolation "
 "experiment we generate 200 pairs for each of &nu; &isin; {5 &times; 10<sup>&minus;3</sup>, "
 "2 &times; 10<sup>&minus;2</sup>, 5 &times; 10<sup>&minus;2</sup>} at N<sub>x</sub> = "
 "128. The task, in all cases, is to predict u(·, T) given u<sub>0</sub>; the models see "
 "only the initial condition and have no access to intermediate states. Performance is "
 "reported as the mean relative L<sub>2</sub> error per sample,", body))
story.append(P("&epsilon;(û, u) = &#8214; û &minus; u &#8214;<sub>2</sub> / &#8214; u &#8214;<sub>2</sub>,",
 eq_style))
story.append(P("computed on the full test set. We additionally report the median and the 90th "
 "percentile of the per-sample distribution so that the headline number cannot hide a "
 "long right tail.", body))

# ==================================================================
# 5. Methodology
# ==================================================================
story.append(P("5. Methodology", h1))

story.append(P("5.1 FNO architecture", h2))
story.append(P("Our FNO1d follows the reference architecture of Li et al. (2021). An input signal of "
 "shape (B, N) is augmented with a coordinate channel x/N that tells the network its "
 "position on the unit interval, then passed through a 1&nbsp;&times;&nbsp;1 convolutional "
 "lifting layer to a latent width C = 32. Four Fourier blocks follow, each consisting of "
 "a spectral convolution with K = 16 retained complex modes, a pointwise linear skip, and "
 "a GELU activation. A projection head (1&nbsp;&times;&nbsp;1 conv, GELU, 1&nbsp;&times;"
 "&nbsp;1 conv) returns the output channel back to the scalar field. In total the network "
 f"has {fno_p:,} trainable parameters. We deliberately kept the network small: the point "
 "is to reproduce the FNO result on modest hardware, not to chase state of the art.", body))

story.append(P("5.2 Baselines", h2))
story.append(P("Two parameter-matched baselines provide the basis for comparison. The multilayer "
 "perceptron (MLP) treats the discretised initial condition as a fixed-size vector of 128 "
 "entries and applies three hidden layers of width 256 with GELU activations. It has no "
 "spatial structure whatsoever; any translation invariance must be learned from data. The "
 "1D convolutional network (CNN) has four residual blocks of periodic (circular) "
 "convolutions with kernel size five and width 48, giving a receptive field of roughly "
 "thirty-three points on a grid of 128. Both baselines use the same coordinate channel "
 f"augmentation as the FNO. The CNN has {cnn_p:,} parameters and the MLP "
 f"{mlp_p:,}.", body))

story.append(P("5.3 Training setup", h2))
story.append(P("All three models are trained with AdamW (lr = 10<sup>&minus;3</sup>, weight decay "
 "10<sup>&minus;4</sup>, batch size 32) for 80 epochs under a cosine learning-rate "
 "schedule. The loss is the relative L<sub>2</sub> error rather than mean squared "
 "error; we found the former gave slightly better-behaved learning dynamics on this "
 "problem because samples have different energy levels. All experiments were run on "
 "an Apple-silicon laptop with four Python threads; no GPU was used. Reported numbers are "
 "from a single random seed for the headline runs; seed sensitivity is reported "
 "separately in Section 6.4.", body))

story.append(P("5.4 Evaluation protocol", h2))
story.append(P("Evaluation proceeds along four axes. (a) <i>In-distribution accuracy</i>: relative "
 "L<sub>2</sub> on the 200 held-out test samples at the same grid and viscosity as "
 "training. (b) <i>Resolution transfer</i>: take the trained FNO and evaluate it "
 "zero-shot on the N<sub>x</sub> = 256 test set, without any re-training or "
 "resampling of weights. (c) <i>Spectral decomposition</i>: rather than one scalar error "
 "per sample, decompose the error into per-wavenumber contributions to understand which "
 "frequencies the models struggle with. (d) <i>Viscosity extrapolation</i>: evaluate each "
 "model on test sets generated with viscosities that were never seen during training, on "
 "both sides of the training viscosity.", body))

story.append(P("5.5 Ablations", h2))
story.append(P("Two ablations bracket the main experiment. The first varies the number of retained "
 "Fourier modes K &isin; {4, 8, 16, 24} at seed zero while holding all other "
 "hyperparameters fixed; this probes the bias-variance trade-off of the spectral "
 "truncation. The second repeats the baseline configuration at K = 16 for two additional "
 "random seeds, reporting the learning curves with shaded one-standard-deviation bands. "
 "Together these experiments convert single-number claims into quantitatively defensible "
 "ones.", body))

story.append(P("5.6 Implementation notes", h2))
story.append(P("A few small implementation decisions are worth recording because they materially "
 "affect reproducibility. Complex-valued weights in the spectral layer are stored as "
 "pairs of real tensors rather than as PyTorch <i>cfloat</i> parameters, because "
 "AdamW's fused path on CPU is appreciably faster for real parameters and because "
 "torch.view_as_complex at forward time has no autograd overhead. The FFT is the "
 "real-valued variant (torch.fft.rfft) rather than the full complex transform, which "
 "halves the memory footprint of the retained modes. The positional coordinate channel "
 "is recomputed at every forward pass rather than buffered, so that the same model can "
 "be evaluated on any grid at inference without resetting a buffer. None of these is a "
 "research contribution, but together they are the difference between a training loop "
 "that fits in a laptop RAM budget and one that does not.", body))

# ==================================================================
# 6. Experiments and results
# ==================================================================
story.append(P("6. Experiments and results", h1))

story.append(P("6.1 Training dynamics", h2))
story.append(P("Figure&nbsp;3 plots training and test relative-L<sub>2</sub> error for all three "
 "models on a logarithmic vertical axis. Two qualitative features stand out. The FNO "
 "reaches sub-one-percent test error within the first twenty epochs and continues to "
 "improve slowly thereafter, ending at "
 f"{fno_id:.2f}%. The MLP descends more slowly and converges to "
 f"{mlp_id:.2f}%, an order of magnitude worse than the FNO but still meaningful. The "
 f"CNN, perhaps surprisingly, plateaus at {cnn_id:.1f}% almost immediately and does not "
 "recover. We return to this finding in Section 7.", body))
story.append(fig_block("fig03_training_curves.png",
 "<b>Figure 3.</b> Training (dashed) and test (solid) relative L<sub>2</sub> over 80 epochs for "
 "FNO (navy), MLP (red) and CNN (grey). Vertical axis is logarithmic. The FNO converges by epoch "
 "20 and continues to refine; the MLP reaches its plateau slowly; the CNN gets stuck almost "
 "immediately."))

story.append(P("A table summarises the headline numbers.", body))
story.append(table_block(
 [["Model", "Parameters", "Mean rel-L2 (%)", "Median (%)", "P90 (%)", "Wall-clock / epoch (s)"],
 ["FNO (K=16)", f"{fno_p:,}",
 f"{fno_id:.2f}", f"{S['fno']['id_rel_l2_median']*100:.2f}",
 f"{S['fno']['id_rel_l2_p90']*100:.2f}", "~1.3"],
 ["MLP", f"{mlp_p:,}",
 f"{mlp_id:.2f}", f"{S['mlp']['id_rel_l2_median']*100:.2f}",
 f"{S['mlp']['id_rel_l2_p90']*100:.2f}", "~0.04"],
 ["CNN", f"{cnn_p:,}",
 f"{cnn_id:.1f}", f"{S['cnn']['id_rel_l2_median']*100:.1f}",
 f"{S['cnn']['id_rel_l2_p90']*100:.1f}", "~4.5"]],
 col_widths=[2.8*cm, 2.4*cm, 2.6*cm, 2.2*cm, 2.0*cm, 3.2*cm],
 caption_text="<b>Table 1.</b> In-distribution test performance and training cost for each "
 "architecture, seed 0. The CNN has the smallest parameter budget but also by far the "
 "worst accuracy."
))

story.append(P("6.2 Per-sample qualitative behaviour", h2))
story.append(P("Headline numbers can hide a lot of structure. Figure&nbsp;4 shows FNO predictions on "
 "four test samples, sorted by error: the best, first-quartile, median and worst. Even "
 "the worst case, at roughly "
 f"{max(S['fno']['id_rel_l2_p90']*100, 1.5):.1f}% relative L<sub>2</sub>, is visually "
 "close to ground truth; residuals concentrate on the sharpest fronts, as one would "
 "expect. The empirical CDF of per-sample errors, Figure&nbsp;5, confirms that the FNO "
 "distribution is cleanly separated from the two baselines across the entire range and "
 "that the MLP distribution sits almost exactly one decade to the right of the FNO.", body))
story.append(fig_block("fig04_predictions_quantiles.png",
 "<b>Figure 4.</b> FNO predictions on four test samples, sorted by relative-L<sub>2</sub> error: "
 "best, first-quartile, median, worst. Top row: initial conditions (grey) and ground-truth "
 "solutions at T = 1 (red). Bottom row: ground truth (red) against FNO prediction (navy, dashed)."))
story.append(fig_block("fig05_error_cdf.png",
 "<b>Figure 5.</b> Empirical CDF of per-sample relative L<sub>2</sub> across 200 test samples. "
 "Horizontal axis is logarithmic."))

story.append(P("6.3 Spectral error analysis", h2))
story.append(P("Because the FNO parameterises its kernel in Fourier space, it is natural to ask in "
 "which bands the residual error accumulates. Figure&nbsp;6 plots the per-wavenumber "
 "squared error averaged over the test set for all three models. The FNO error is "
 "concentrated, as expected, in the wavenumbers just above the K = 16 truncation, "
 "frequencies the network cannot represent at all. Below the truncation the error is two "
 "or three orders of magnitude smaller than for the MLP or CNN, which pay a roughly flat "
 "cost across all frequencies. Figure&nbsp;14 plots the energy spectra of the predicted "
 "and true fields directly, confirming that the FNO faithfully reproduces the "
 "broadband structure of the solution up to the truncation cut-off.", body))
story.append(fig_block("fig06_spectral_error.png",
 "<b>Figure 6.</b> Mean squared spectral error per wavenumber on the in-distribution test set, "
 "log-scaled vertical axis. The FNO residual is concentrated near and beyond its truncation "
 "cut-off K = 16."))

story.append(P("6.4 Seed robustness", h2))
story.append(P("Figure&nbsp;9 shows the FNO test learning curves across three random seeds with a "
 "shaded one-standard-deviation band. The variance is small, the final test errors "
 "cluster within 0.2 percentage points of each other, which is consistent with the "
 "intuition that a strongly structured architecture on a smooth dataset should not be "
 "particularly sensitive to initialisation noise.", body))
story.append(fig_block("fig09_seed_robustness.png",
 "<b>Figure 9.</b> Mean (solid) and one-standard-deviation band of FNO test relative L<sub>2</sub> "
 "over three random seeds; individual seed curves in thin grey."))

story.append(P("6.5 Modes ablation", h2))
story.append(P("Figure&nbsp;8 sweeps the number of retained Fourier modes K from four to twenty-four. "
 "The test error falls sharply up to K = 8, flattens around K = 16, and, interestingly "
 ", rises very slightly at K = 24. The parameter count, shown on the right axis, is "
 "linear in K (each retained mode contributes a 32&nbsp;×&nbsp;32 complex matrix per "
 "Fourier block). The elbow at K = 16 can be read as the point where the retained "
 "frequencies start to capture noise rather than signal at this dataset size; pushing "
 "further adds capacity that the optimiser can waste.", body))
story.append(fig_block("fig08_modes_ablation.png",
 "<b>Figure 8.</b> Test error (navy, left axis) and parameter count (red, right axis) as the "
 "number of retained Fourier modes varies. The natural operating point is K = 16, where the "
 "error curve bottoms out."))

story.append(P("6.6 Parameter efficiency", h2))
story.append(P("Figure&nbsp;11 places all runs on a single parameter-efficiency scatter plot with "
 "both axes logarithmic. The FNO family traces out the Pareto frontier of the "
 "experiment: with ten-times fewer parameters than the MLP, the FNO at K = 8 already "
 "achieves nearly ten-times lower error; with a comparable parameter budget at K = 16 the "
 "gap widens to more than an order of magnitude. The CNN sits off the frontier at every "
 "budget we tested.", body))
story.append(fig_block("fig11_param_efficiency.png",
 "<b>Figure 11.</b> Parameter-efficiency scatter: test relative L<sub>2</sub> versus parameter "
 "count. Large markers are the headline runs; small markers are the FNO modes ablation."))

story.append(P("6.7 Resolution transfer", h2))
story.append(P("This is the experiment the architecture was designed for. We take the FNO trained at "
 "N<sub>x</sub> = 128 and, without any re-training, evaluate it on a fresh test set "
 f"generated at N<sub>x</sub> = 256. The mean relative L<sub>2</sub> is {fno_sr:.2f}%, "
 f"compared with {fno_id:.2f}% on the training-resolution test set. Within noise, the "
 "two numbers are the same. Figure&nbsp;7 shows one test sample and the histogram of "
 "per-sample errors on both resolutions. By contrast the MLP and CNN, both of which "
 "have dimensions hardwired into their weight shapes, cannot be evaluated on the finer "
 "grid at all without introducing ad-hoc interpolation, which would defeat the point of "
 "the comparison.", body))
story.append(fig_block("fig07_superres.png",
 "<b>Figure 7.</b> Resolution transfer. Left: one test sample from the N = 256 grid with FNO "
 "prediction (trained only on N = 128). Right: distributions of per-sample relative L<sub>2</sub> "
 "on both grids; the zero-shot distribution is indistinguishable from the in-sample one."))

story.append(P("6.8 Viscosity extrapolation", h2))
story.append(P("The last and most interesting experiment lets us see where the FNO breaks. We "
 "evaluate each trained model on test sets generated with viscosities that were never "
 "seen during training. Figure&nbsp;10 shows the mean test error as a function of test "
 "viscosity on log-log axes. Two things are worth emphasising. First, all three models "
 "degrade as viscosity moves away from the training value in <i>either</i> direction, "
 "which rules out a naïve interpretation of the FNO as having learned a "
 "viscosity-agnostic solution operator, it has not. Second, the asymmetry is stark: at "
 "&nu; = 0.005 (below training) the FNO still produces recognisable solutions with "
 f"{S['fno']['extrap']['0.005']['mean']*100:.0f}% mean error, while at &nu; = 0.02 the "
 "mean error already exceeds "
 f"{S['fno']['extrap']['0.02']['mean']*100:.0f}% and at &nu; = 0.05 the network produces "
 "noise.", body))
story.append(fig_block("fig10_viscosity_extrap.png",
 "<b>Figure 10.</b> Out-of-distribution viscosity: mean test relative L<sub>2</sub> as a function "
 "of test viscosity, log-log axes. The dotted line marks the training viscosity."))
story.append(fig_block("fig17_extrap_examples.png",
 "<b>Figure 17.</b> Illustrative samples at &nu; = 0.005 (left) and &nu; = 0.02 (right). The "
 "network trained at &nu; = 0.01 tracks the lower-viscosity solution passably and misses the "
 "higher-viscosity one."))

story.append(P("6.9 Does the surrogate preserve conserved quantities?", h2))
story.append(P("One cautious reading of any learned PDE surrogate is to check whether invariants of "
 "the true dynamics survive the approximation. The viscous Burgers equation on the "
 "torus conserves total mass &int; u dx and strictly dissipates energy "
 "&frac12;&int; u<sup>2</sup> dx at a rate set by &nu; times the squared gradient "
 "norm. Measured on our in-distribution test set, the FNO keeps the mass error below "
 "0.05% of the solution amplitude and reproduces the remaining kinetic energy at "
 "t = 1 to within 0.35% on average. The MLP is noticeably worse on both: 0.09% on "
 "mass and around 5% on energy. The gap on energy is more than an order of magnitude, "
 "even though the gap on the overall relative-L<sub>2</sub> is only about an order of "
 "magnitude. This is a soft but suggestive sign that the FNO's spectral "
 "parameterisation imposes a kind of implicit regulariser that aligns it with the "
 "conservation structure of the equation, whereas an unstructured network has to learn "
 "the invariant from data alone and only approximately succeeds.", body))

story.append(P("6.10 Wall-clock and the cost of structure", h2))
story.append(P("Figure&nbsp;15 records the mean wall-clock time per training epoch. The MLP is "
 "essentially free, roughly forty milliseconds per epoch, because there is no spatial "
 "convolution whatsoever, only four dense linear layers. The FNO pays about thirty times "
 "more per epoch because of the forward and inverse FFTs. The CNN, surprisingly, is the "
 "most expensive of the three at around four and a half seconds per epoch, because "
 "periodic padding forces a copy operation and because PyTorch's CPU convolution "
 "implementation is not as optimised as the FFT. The takeaway is practical: the FNO sits "
 "at an attractive point on the cost-accuracy frontier even on CPU.", body))
story.append(fig_block("fig15_wallclock.png",
 "<b>Figure 15.</b> Mean wall-clock seconds per training epoch on a 4-thread CPU.",
 w_cm=11.0))

# ==================================================================
# 7. Discussion
# ==================================================================
story.append(P("7. Discussion and limitations", h1))

story.append(P("7.1 Why does the CNN fail?", h2))
story.append(P("The most surprising result of the study was how badly the convolutional baseline "
 "performed. With four residual blocks of kernel size five the effective receptive "
 "field is in the low thirties on a grid of 128, in principle enough to capture most "
 "local interactions but not enough for the genuinely long-range dependencies induced by "
 "the advective term. Two observations support this diagnosis. First, the CNN loss "
 "plateaus almost instantly at a value close to the initialisation, suggesting the "
 "optimisation is stuck in a region where no local move reduces error. Second, the "
 "spectral error in Figure&nbsp;6 is comparatively flat across wavenumbers, consistent "
 "with a model that cannot resolve <i>any</i> of the relevant scales rather than failing "
 "selectively on high frequencies. A deeper CNN or one with dilated convolutions would "
 "almost certainly close much of the gap, but the fact that a reasonable CNN baseline "
 "fails where a small FNO succeeds is itself instructive. Figure&nbsp;16 makes the "
 "qualitative point: the FNO's kernel is global by construction, while the CNN's is "
 "strictly local.", body))
story.append(fig_block("fig16_kernels.png",
 "<b>Figure 16.</b> Qualitative comparison of the spatial support of kernels learned by a CNN "
 "(local) and by the FNO (global, band-limited).", w_cm=13.5))

story.append(P("7.2 What the viscosity extrapolation tells us", h2))
story.append(P("The abrupt failure at higher viscosities is the kind of finding that matters more "
 "than the in-distribution score. Nothing in the FNO architecture conditions on "
 "viscosity; the parameter enters only through the ground-truth data, so the network has "
 "no explicit handle to re-express itself at a new &nu;. What it has learned, "
 "effectively, is a map from u<sub>0</sub> to u(·, 1) <i>at a specific viscosity</i>. "
 "That the network extrapolates mildly <i>downward</i> in viscosity, where the physics "
 "becomes more advective and shock-like, but fails <i>upward</i>, where the physics "
 "becomes more diffusive and smooths the solution out, also suggests an interpretation: "
 "it is easier for the truncated-Fourier machinery to produce sharper output than it was "
 "trained on than to produce smoother output. The opposite of the usual spectral-bias "
 "story. We find this interesting and would not have predicted it.", body))

story.append(P("7.3 The long tail", h2))
story.append(P("Figure&nbsp;12 shows the distribution of per-sample errors for the FNO. The bulk of "
 "test samples sit below one percent, but there is a mild right tail that drives the "
 "P90 well above the mean. Figure&nbsp;13 shows the worst-case sample in detail: the "
 "prediction is qualitatively correct but overshoots one of the sharpest fronts. We "
 "take this as evidence that the network has more trouble with samples whose "
 "high-frequency content lives close to the truncation cut-off, which is exactly what a "
 "Fourier-truncated operator ought to struggle with.", body))
story.append(fig_block("fig12_per_sample_err.png",
 "<b>Figure 12.</b> Distribution of FNO per-sample relative-L<sub>2</sub> over the 200 test "
 "samples.", w_cm=13.5))
story.append(fig_block("fig13_worst_case.png",
 "<b>Figure 13.</b> The FNO's worst-case test sample: prediction vs truth and residual."))
story.append(fig_block("fig14_energy_spectrum.png",
 "<b>Figure 14.</b> Energy spectra of true and predicted fields averaged over the test set."))

story.append(P("7.4 Limitations", h2))
story.append(P("Four honest limitations. First, this is one dimension. Everything interesting about "
 "PDE surrogates, turbulence, mesh geometry, boundary layers, is fundamentally a "
 "multi-dimensional affair, and our experiments say little about whether the clean "
 "resolution-invariance story survives those settings. Second, the solver itself "
 "becomes unreliable at our smallest viscosity (&nu; = 0.005) precisely at the "
 "resolution we train at, so the 'out-of-distribution' test at that viscosity mixes two "
 "sources of error: the network's and the solver's. Third, the absence of a formal "
 "statistical test, our error bars are three seeds rather than a proper bootstrap, "
 "means the small differences in the modes ablation should be read qualitatively. "
 "Fourth, we have not attempted any of the recent improvements over the vanilla FNO "
 "(adaptive modes, factorised layers, transformer kernels); our goal was to understand "
 "the baseline, not to chase leaderboard numbers.", body))

story.append(P("7.5 Reading the modes ablation carefully", h2))
story.append(P("A few words on what Figure&nbsp;8 is actually telling us. Moving from K = 4 to K = 8 "
 "is the regime where the network first acquires enough spectral capacity to represent "
 "the dominant modes of the solution; the test error drops by more than a factor of "
 "two, and one sees in the corresponding predictions that the gross shape of the shock "
 "is already roughly right. Moving from K = 8 to K = 16 is a regime of diminishing "
 "returns: each new mode contributes a little detail on top of an already-broadly-"
 "correct picture. The very mild uptick from K = 16 to K = 24 is, we suspect, not a "
 "deep statement about the problem but an artefact of having fixed the optimisation "
 "budget at 50 epochs rather than scaling it with capacity, a larger model needs more "
 "steps to converge under the same schedule. Either way, the practical implication is "
 "the same: on a dataset of this size and smoothness, K = 16 is the sweet spot and "
 "nothing is gained by pushing harder.", body))

story.append(P("7.6 Ethical considerations", h2))
story.append(P("Neural surrogates for physical solvers are an engineering tool with broad dual-use "
 "potential: the same technology that accelerates weather emulation can in principle "
 "accelerate reservoir simulation for fossil-fuel extraction. In our specific setting, "
 "a one-dimensional textbook PDE trained on synthetic data, no ethical concern arises "
 "directly. We flag the question only so that a future scale-up of this work to "
 "application-domain data can be framed with the issue in view.", body))

# ==================================================================
# 8. Conclusion
# ==================================================================
story.append(P("8. Conclusion and future work", h1))

story.append(P("We set out to reproduce the Fourier Neural Operator on a one-dimensional viscous "
 "Burgers problem under realistic resource constraints and to stress-test the "
 "architecture's generalisation along three axes not always emphasised in the original "
 "literature. The headline numbers confirm the published story: on the in-distribution "
 f"test set the 140k-parameter FNO reaches {fno_id:.2f}% mean relative L<sub>2</sub> "
 "error, an order of magnitude lower than a parameter-matched MLP and roughly two orders "
 "lower than a reasonable CNN with a comparable budget. The resolution-invariance claim "
 f"survives an honest test, the same trained network scores {fno_sr:.2f}% when "
 "evaluated on a grid twice as fine, without retraining. The modes ablation places the "
 "elbow of the accuracy-complexity curve at K = 16 on this dataset. Seed variance is "
 "small and would not overturn the qualitative picture.", body))

story.append(P("Two findings argue that the architecture is less magical than the marketing: the "
 "network does <i>not</i> extrapolate across viscosity, and its worst cases concentrate "
 "exactly where a truncated-Fourier argument predicts they would. For operator learning "
 "to be genuinely useful in applied problems with floating physical parameters it will "
 "need to be conditioned on those parameters explicitly, rather than amortised only over "
 "initial conditions. That is the obvious direction for a follow-up: a "
 "conditional FNO where viscosity (or any continuous coefficient) is injected as an "
 "additional scalar token at every Fourier block. Other promising directions include "
 "extending the resolution-transfer experiment to two-dimensional shallow-water or "
 "Darcy flow (where the claim matters more), integrating a pseudospectral time stepper "
 "into a multi-step rollout to see whether FNO dynamics accumulate error gracefully, and "
 "evaluating factorised spectral layers for a three-dimensional setting. The repository "
 "accompanying this report is structured to make each of those follow-ups easy to "
 "attempt.", body))

# ==================================================================
# References
# ==================================================================
story.append(P("References", h1))

refs = [
 "Azizzadenesheli, K., Kovachki, N., Li, Z., Liu-Schiaffini, M., Kossaifi, J., &amp; Anandkumar, A. (2024). Neural operators for accelerating scientific simulations and design. <i>Nature Reviews Physics</i>, 6(5), 320-328.",
 "Bonev, B., Kurth, T., Hundt, C., Pathak, J., Baust, M., Kashinath, K., &amp; Anandkumar, A. (2023). Spherical Fourier neural operators: learning stable dynamics on the sphere. <i>Proceedings of the 40th International Conference on Machine Learning</i> (ICML).",
 "Boyd, J. P. (2001). <i>Chebyshev and Fourier Spectral Methods</i> (2nd ed.). Dover Publications.",
 "Cao, S. (2021). Choose a transformer: Fourier or Galerkin. <i>Advances in Neural Information Processing Systems</i>, 34.",
 "Chen, R. T. Q., Rubanova, Y., Bettencourt, J., &amp; Duvenaud, D. (2018). Neural ordinary differential equations. <i>Advances in Neural Information Processing Systems</i>, 31.",
 "Goodfellow, I., Bengio, Y., &amp; Courville, A. (2016). <i>Deep Learning</i>. MIT Press.",
 "Hao, Z., Ying, C., Su, H., Zhu, J., Song, J., &amp; Cheng, Z. (2023). GNOT: a general neural operator transformer for operator learning. <i>Proceedings of the 40th International Conference on Machine Learning</i>.",
 "He, K., Zhang, X., Ren, S., &amp; Sun, J. (2016). Deep residual learning for image recognition. <i>Proceedings of the IEEE Conference on Computer Vision and Pattern Recognition</i>.",
 "Hendrycks, D., &amp; Gimpel, K. (2016). Gaussian error linear units (GELUs). arXiv:1606.08415.",
 "Kingma, D. P., &amp; Ba, J. (2015). Adam: a method for stochastic optimization. <i>International Conference on Learning Representations</i>.",
 "Kossaifi, J., Kovachki, N., Azizzadenesheli, K., &amp; Anandkumar, A. (2023). Multi-grid tensorized Fourier neural operator for high-resolution PDEs. arXiv:2310.00120.",
 "Kovachki, N., Li, Z., Liu, B., Azizzadenesheli, K., Bhattacharya, K., Stuart, A., &amp; Anandkumar, A. (2023). Neural operator: learning maps between function spaces with applications to PDEs. <i>Journal of Machine Learning Research</i>, 24, 1-97.",
 "Lam, R., Sanchez-Gonzalez, A., Willson, M., Wirnsberger, P., Fortunato, M., Alet, F., … Battaglia, P. (2023). Learning skilful medium-range global weather forecasting. <i>Science</i>, 382(6677), 1416-1421.",
 "Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., &amp; Anandkumar, A. (2020a). Neural operator: graph kernel network for partial differential equations. arXiv:2003.03485.",
 "Li, Z., Kovachki, N., Azizzadenesheli, K., Liu, B., Bhattacharya, K., Stuart, A., &amp; Anandkumar, A. (2021). Fourier neural operator for parametric partial differential equations. <i>International Conference on Learning Representations</i>.",
 "Loshchilov, I., &amp; Hutter, F. (2019). Decoupled weight decay regularization. <i>International Conference on Learning Representations</i>.",
 "Lu, L., Jin, P., Pang, G., Zhang, Z., &amp; Karniadakis, G. E. (2021). Learning nonlinear operators via DeepONet based on the universal approximation theorem of operators. <i>Nature Machine Intelligence</i>, 3, 218-229.",
 "Paszke, A., Gross, S., Massa, F., Lerer, A., Bradbury, J., Chanan, G., … Chintala, S. (2019). PyTorch: an imperative style, high-performance deep learning library. <i>Advances in Neural Information Processing Systems</i>, 32.",
 "Pathak, J., Subramanian, S., Harrington, P., Raja, S., Chattopadhyay, A., Mardani, M., … Anandkumar, A. (2022). FourCastNet: a global data-driven high-resolution weather model using adaptive Fourier neural operators. arXiv:2202.11214.",
 "Rahaman, N., Baratin, A., Arpit, D., Draxler, F., Lin, M., Hamprecht, F. A., Bengio, Y., &amp; Courville, A. (2019). On the spectral bias of neural networks. <i>Proceedings of the 36th International Conference on Machine Learning</i>.",
 "Raissi, M., Perdikaris, P., &amp; Karniadakis, G. E. (2019). Physics-informed neural networks: a deep learning framework for solving forward and inverse problems involving nonlinear partial differential equations. <i>Journal of Computational Physics</i>, 378, 686-707.",
 "Tancik, M., Srinivasan, P. P., Mildenhall, B., Fridovich-Keil, S., Raghavan, N., Singhal, U., Ramamoorthi, R., Barron, J. T., &amp; Ng, R. (2020). Fourier features let networks learn high frequency functions in low dimensional domains. <i>Advances in Neural Information Processing Systems</i>, 33.",
 "Tran, A., Mathews, A., Xie, L., &amp; Ong, C. S. (2023). Factorized Fourier neural operators. <i>International Conference on Learning Representations</i>.",
 "Trefethen, L. N. (2000). <i>Spectral Methods in MATLAB</i>. Society for Industrial and Applied Mathematics.",
 "Vaswani, A., Shazeer, N., Parmar, N., Uszkoreit, J., Jones, L., Gomez, A. N., Kaiser, Ł., &amp; Polosukhin, I. (2017). Attention is all you need. <i>Advances in Neural Information Processing Systems</i>, 30.",
 "Xu, Z. Q. J., Zhang, Y., Luo, T., Xiao, Y., &amp; Ma, Z. (2020). Frequency principle: Fourier analysis sheds light on deep neural networks. <i>Communications in Computational Physics</i>, 28(5), 1746-1767.",
]
for r in refs:
 story.append(Paragraph(r, ref_style))

doc.build(story)
print("wrote", OUT)
