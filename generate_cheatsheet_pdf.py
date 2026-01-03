from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, List, Tuple


CONTENT = r"""
### A. Probability & inequalities
- LOTUS:
  - X ~ P_X: E[g(X)] = ∫ g(x) P_X(dx)
  - density f_X: E[g(X)] = ∫_{R^d} g(x) f_X(x) dx
- Jensen:
  - convex φ: φ(E[X]) ≤ E[φ(X)]
  - concave φ: φ(E[X]) ≥ E[φ(X)]
- Cauchy–Schwarz: |E[XY]| ≤ √(E[X²] E[Y²])
- Markov: X ≥ 0: P(X ≥ a) ≤ E[X]/a
- Chebyshev: P(|X − μ| ≥ a) ≤ Var(X)/a²
- Hoeffding (bounded): X_i ∈ [a_i,b_i] indep:
  - P( X̄ − E[X] ≥ t ) ≤ exp( − 2 n² t² / Σ_i (b_i − a_i)² )
- LLN (SLLN):
  - i.i.d., E|X| < ∞: X̄_n → E[X] a.s.
- CLT:
  - i.i.d., E[X]=μ, Var(X)=σ²<∞: √n (X̄_n − μ) ⇒ N(0,σ²)
- Delta-method:
  - √n(θ̂_n − θ) ⇒ N(0,Σ), g∈C¹:
  - √n( g(θ̂_n) − g(θ) ) ⇒ N(0, ∇g(θ)ᵀ Σ ∇g(θ))

### B. Random variable simulation
- Inverse-CDF:
  - U ~ U(0,1), X = F^{-1}(U), F^{-1}(u)=inf{x: F(x) ≥ u}
- Rejection (accept–reject):
  - target density ∝ f, proposal g, constant c s.t. f ≤ c g
  - sample Y~g, U~U(0,1); accept if U ≤ f(Y)/(c g(Y))
  - P(accept)=1/c; cost multiplier ≈ c
- Box–Muller (2D Gaussian):
  - U1,U2 ~ U(0,1) i.i.d.
  - Z1=√(−2 ln U1) cos(2π U2), Z2=√(−2 ln U1) sin(2π U2)
- Gaussian copula:
  - Z ~ N(0,Σ); U_i=Φ(Z_i); X_i=F_i^{-1}(U_i)
- Conditioning:
  - E[φ(X)] = E[ E(φ(X) | Y) ]; simulate Y then X|Y
- Mixtures:
  - X ~ Σ_k p_k P_k: sample K~Cat(p_k), then X~P_K

### C. Monte-Carlo basics
- Estimator:
  - m=E[X], i.i.d. X1..XM: m̂_M = (1/M) Σ_i X_i
- Bias/variance/MSE/RMSE:
  - Bias(m̂)=E[m̂]−m
  - Var(m̂_M)=Var(X)/M
  - MSE=Bias²+Var, RMSE=√MSE
- CLT + CI:
  - √M(m̂_M−m) ⇒ N(0,σ²), σ²=Var(X)
  - asymptotic (1−α) CI: m̂_M ± z_{1−α/2} σ̂_M / √M
- Complexity for target RMSE ε:
  - unbiased: M = Θ(ε^{−2})
  - biased: choose M,n with Bias(n)² + Var(n)/M ≤ ε²
- Optimal allocation (strata):
  - strata h: prob p_h, within-std σ_h, samples m_h, total M=Σ_h m_h
  - Var( m̂ ) = Σ_h p_h² σ_h² / m_h
  - optimum: m_h ∝ p_h σ_h

### D. Variance Reduction
- Antithetic:
  - U ~ U(0,1)^d; use U and 1−U
  - estimator: ½ ( f(U) + f(1−U) )
  - Var = ¼( Var f(U)+Var f(1−U)+2 Cov(f(U),f(1−U)) )
- Control variates (single):
  - target Y, control Z, known E[Z]
  - Y^(c)=Y − β (Z−E[Z])
  - β* = Cov(Y,Z) / Var(Z)
  - Var(Y^(c)_{β*}) = Var(Y)(1−ρ²), ρ=Corr(Y,Z)
- Control variates (vector):
  - Z∈R^k: β* = Σ_ZZ^{-1} Σ_ZY
- Stratification:
  - estimator Σ_h p_h Ȳ_h; optimum m_h ∝ p_h σ_h
- Importance sampling (IS):
  - m = E_P[φ(X)] = E_Q[ φ(X) L ], L=dP/dQ
  - “zero-variance” (φ≥0): q*(x) ∝ φ(x) p(x)
  - exponential tilting q_θ ∝ e^{θᵀ T(x)} p(x); choose θ to reduce Var(φ L)
- CRN:
  - for Δ=E[f(X)]−E[g(X)]: couple with same U to raise Corr(f,g)
- Cross-entropy (CE):
  - parametric q_θ; update θ via KL minimization to elite/target; iterate

### E. QMC
- Setup:
  - I = ∫_[0,1]^d f(u) du; I_n=(1/n) Σ_{k=1}^n f(ξ_k)
- Star discrepancy:
  - D_n* = sup_{v∈[0,1]^d} | (1/n) Σ 1_{ξ_k∈[0,v]} − Π_i v_i |
- Koksma–Hlawka:
  - |I_n − I| ≤ V(f) D_n*
- Rates (typical):
  - D_n* = O(n^{−1} (log n)^d) for low-discrepancy constructions

### F. Randomised QMC (RQMC)
- Random shift:
  - u.d. (ξ_k), U ~ U([0,1]^d), shifted points ξ̃_k = {U + ξ_k}
  - unbiased: E[ I_n(U) ] = ∫ f
- RQMC-as-MC:
  - I_n(U)=(1/n) Σ f({U+ξ_k})
  - outer MC: Î = (1/M) Σ_{m=1}^M I_n(U_m)
  - √M(Î−I) ⇒ N(0,σ_n²), σ_n²=Var(I_n(U))
- Variance bound via discrepancy (finite variation):
  - σ_n² ≲ D_n*² = O(n^{−2} (log n)^{2d})

### G. SDE simulation
- SDE:
  - dX_t = b(t,X_t) dt + σ(t,X_t) dW_t
- Euler–Maruyama:
  - t_k=kT/n, ΔW_k ~ N(0,Δt)
  - X̄_{t_{k+1}} = X̄_{t_k} + b(t_k,X̄_{t_k})Δt + σ(t_k,X̄_{t_k})ΔW_k
- Strong error (Euler):
  - Lipschitz + time-Hölder (HT^β): || sup_{t≤T} |X_t−X̄_t| ||_{L^p} = O(n^{−(1/2 ∧ β)})
- Milstein (1D):
  - X̄_{k+1}=X̄_k + bΔt + σΔW + ½ σ σ' ( (ΔW)² − Δt )
- Weak error expansion (Talay–Tubaro):
  - E[f(X_T)] − E[f(X̄_T)] = Σ_{j=1}^R c_j n^{−j} + O(n^{−(R+1)})
- Bias/variance (pricing):
  - MSE ≈ Bias(n)² + Var(f(X̄_T))/M
- Richardson–Romberg:
  - 2-level: I_RR = 2 E[f(X̄_T^{(2n)})] − E[f(X̄_T^{(n)})] ⇒ O(n^{−2}) bias (consistent coupling)

### H. Greeks
- Premium: V(θ)=E[ φ(X_T^θ) ]
- Pathwise (PW):
  - if interchange valid: ∂_θ V(θ) = E[ ∂_θ φ(X_T^θ) ]
  - chain rule: ∂_θ V = E[ φ'(X_T^θ) · ∂_θ X_T^θ ]
- Likelihood ratio / score (LRM):
  - density p_θ: ∂_θ V = E_θ[ φ(X) · ∂_θ log p_θ(X) ]
- Tangent process:
  - Y_t = ∂_θ X_t^θ solves linearized SDE; PW uses φ'(X_T)Y_T
- Hybrid:
  - PW for smooth parts; LRM / Bismut for kinks/indicators
- Bismut / Malliavin-style weight (1D diffusion logic):
  - represent E[f'(X_T)] as E[f(X_T) · weight(W, X, tangent)]

### I. Proof-idea extraction (repo major results used above)
- Thm 1.2 (Fundamental simulation / transport):
  - Statement: E Polish ⇒ ∃ Borel Φ:[0,1]→E s.t. P_X = λ ∘ Φ^{-1}; X =^d Φ(U)
  - Assumptions: Polish space
  - Key trick: measurable transport / Skorokhod “brick”
  - Skeleton: construct Φ pushing Lebesgue to P_X
- Prop 1.1 (Inverse CDF):
  - Statement: X=F^{-1}(U) ⇒ X~μ
  - Key trick: {F^{-1}(U)≤x} = {U≤F(x)}
- Thm 2.1 (Differentiate under expectation):
  - Statement: domination of difference quotient / derivative ⇒ ∂ E = E ∂
  - Key trick: dominated convergence on difference quotients
- Thm 3.2 (Adaptive control variate):
  - Statement: adaptive β̂_{k-1} ⇒ unbiased; a.s. conv; CLT with minimal variance
  - Key trick: martingale increments + bracket + Slutsky + Kronecker
- Thm 4.1 (Glivenko–Cantelli on [0,1]^d):
  - Key trick: separability of C([0,1]^d) + dense countable set + union of null sets
- Prop 4.3 (Koksma–Hlawka):
  - Key trick: signed measure for quadrature error; Fubini; discrepancy bound
- Thm 4.2 (Proïnov):
  - Key trick: mesh/boxes + modulus of continuity tied to discrepancy
- Prop 4.7 (Random shift):
  - Key trick: Weyl criterion / Fourier modes
- Thm 7.2 (Strong Euler rate):
  - Key trick: BDG + Grönwall + Lipschitz/Hölder bounds
- Thm 7.8 (Talay–Tubaro weak expansion):
  - Key trick: PDE (generator) + telescoping sum + Itô–Taylor
- Thm 9.2 (Bismut formula):
  - Key trick: Girsanov shift + differentiate at ε=0 + tangent process

### J. Exercise-pattern library (from repo)
- Inverse-transform:
  - template: event identity → cdf
  - pitfalls: atoms; left/right inverse
- Accept–reject:
  - template: conditional law under acceptance; P(acc)=1/c
  - pitfalls: support mismatch; unbounded f/g
- MC CI sizing:
  - template: CLT CI; solve M for half-width
  - pitfalls: heavy tails; dependence
- Differentiate-under-E (Greeks):
  - template: verify domination; apply Thm 2.1; handle kinks via LRM/Bismut
  - pitfalls: non-differentiability on positive-prob sets
- Control variate:
  - template: minimize quadratic in β; β*=Cov/Var; variance factor 1−ρ²
  - pitfalls: estimating β; weak correlation
- QMC discrepancy:
  - template: KH; insert D_n* rate
  - pitfalls: f not bounded-variation; wrong dimension
- RQMC:
  - template: unbiasedness by shift; outer CLT; bound Var via discrepancy
  - pitfalls: no CI without outer randomization
- Euler error:
  - template: BDG+Grönwall; L^p→a.s. via Borel–Cantelli
  - pitfalls: stepwise vs continuous; path-dependent payoffs
- Richardson–Romberg:
  - template: cancel leading bias term(s) with weights; enforce consistent increments
  - pitfalls: inconsistent coupling inflates variance

### K. Exam reflex checklist (method selection)
- If plain i.i.d. available:
  - use MC + CLT CI; add VR if variance high (antithetic / CV / strat / IS)
- If integral on [0,1]^d:
  - if finite-variation/smooth & moderate d: QMC; if need CI: RQMC (random shift)
- If SDE pricing:
  - use Euler (weak order 1); reduce bias via Richardson–Romberg; allocate (n,M) via MSE
- If Greeks:
  - smooth payoff: PW + tangent
  - kink/indicator: LRM or Bismut/Malliavin-style weight
""".strip()


@dataclass(frozen=True)
class Line:
    kind: str  # "h3" | "bullet" | "text"
    indent: int
    text: str


def parse_content(raw: str) -> List[Line]:
    out: List[Line] = []
    for ln in raw.splitlines():
        if not ln.strip():
            out.append(Line(kind="text", indent=0, text=""))
            continue
        if ln.startswith("### "):
            out.append(Line(kind="h3", indent=0, text=ln[4:].strip()))
            continue
        # bullets: "- " or "  - " etc
        stripped = ln.lstrip(" ")
        indent_spaces = len(ln) - len(stripped)
        if stripped.startswith("- "):
            out.append(Line(kind="bullet", indent=indent_spaces // 2, text=stripped[2:].strip()))
        else:
            out.append(Line(kind="text", indent=indent_spaces // 2, text=stripped.rstrip()))
    return out


def find_font_paths() -> Tuple[str | None, str | None]:
    candidates = [
        ("/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf", "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf"),
        ("/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf", "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf"),
    ]
    for reg, bold in candidates:
        if Path(reg).exists() and Path(bold).exists():
            return reg, bold
    return None, None


def build_pdf(output_path: Path) -> None:
    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.lib.units import mm
    from reportlab.lib import colors
    from reportlab.pdfbase import pdfmetrics
    from reportlab.pdfbase.ttfonts import TTFont
    from reportlab.platypus import (
        BaseDocTemplate,
        Frame,
        PageTemplate,
        Paragraph,
        Spacer,
        ListFlowable,
        ListItem,
    )
    from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet

    reg_path, bold_path = find_font_paths()
    font_reg = "Helvetica"
    font_bold = "Helvetica-Bold"
    if reg_path and bold_path:
        pdfmetrics.registerFont(TTFont("DejaVuSans", reg_path))
        pdfmetrics.registerFont(TTFont("DejaVuSans-Bold", bold_path))
        font_reg = "DejaVuSans"
        font_bold = "DejaVuSans-Bold"

    pagesize = landscape(A4)
    doc = BaseDocTemplate(
        str(output_path),
        pagesize=pagesize,
        leftMargin=8 * mm,
        rightMargin=8 * mm,
        topMargin=8 * mm,
        bottomMargin=8 * mm,
        title="Numerical Probability / Monte Carlo Cheat Sheet",
        author="Generated from repository notes",
    )

    W, H = pagesize
    gutter = 6 * mm
    col_w = (W - doc.leftMargin - doc.rightMargin - gutter) / 2.0
    frame1 = Frame(doc.leftMargin, doc.bottomMargin, col_w, H - doc.topMargin - doc.bottomMargin, id="col1")
    frame2 = Frame(doc.leftMargin + col_w + gutter, doc.bottomMargin, col_w, H - doc.topMargin - doc.bottomMargin, id="col2")

    def on_page(canvas, _doc):
        canvas.setFillColor(colors.black)
        canvas.setFont(font_reg, 7)
        canvas.drawRightString(W - 6 * mm, 5 * mm, f"page {_doc.page}")

    doc.addPageTemplates([PageTemplate(id="twoCol", frames=[frame1, frame2], onPage=on_page)])

    styles = getSampleStyleSheet()
    h3 = ParagraphStyle(
        "h3",
        parent=styles["Heading3"],
        fontName=font_bold,
        fontSize=10,
        leading=11,
        spaceBefore=3,
        spaceAfter=2,
    )
    body = ParagraphStyle(
        "body",
        parent=styles["BodyText"],
        fontName=font_reg,
        fontSize=8,
        leading=9.2,
        spaceBefore=0,
        spaceAfter=0,
    )
    body_bold = ParagraphStyle(
        "body_bold",
        parent=body,
        fontName=font_bold,
    )

    lines = parse_content(CONTENT)
    story: List[object] = []

    # Build flowables with nested bullets.
    # We'll accumulate bullets at the same indentation into ListFlowable blocks.
    i = 0
    while i < len(lines):
        ln = lines[i]
        if ln.kind == "text" and ln.text == "":
            story.append(Spacer(1, 2))
            i += 1
            continue
        if ln.kind == "h3":
            story.append(Paragraph(ln.text, h3))
            i += 1
            continue
        if ln.kind == "bullet":
            # gather consecutive bullet/text lines to preserve indentation structure
            block: List[Line] = []
            while i < len(lines) and lines[i].kind in ("bullet", "text") and not (lines[i].kind == "text" and lines[i].text == ""):
                if lines[i].kind == "h3":
                    break
                block.append(lines[i])
                i += 1
            story.extend(_render_bullet_block(block, body, body_bold))
            continue
        # plain text line (rare)
        story.append(Paragraph(escape_xml(ln.text), body))
        i += 1

    doc.build(story)


def escape_xml(s: str) -> str:
    return (
        s.replace("&", "&amp;")
        .replace("<", "&lt;")
        .replace(">", "&gt;")
    )


def _render_bullet_block(block: List[Line], body, body_bold):
    """
    Render bullets as indented paragraphs with a bullet glyph.
    (Avoids nested ListFlowable/ListItem internals and keeps layout compact.)
    """
    from reportlab.platypus import Paragraph, Spacer
    from reportlab.lib.styles import ParagraphStyle

    # Normalize: attach continuation text to previous bullet when possible.
    merged: List[Line] = []
    for ln in block:
        if ln.kind == "text" and merged and merged[-1].kind == "bullet" and ln.indent >= merged[-1].indent:
            prev = merged[-1]
            merged[-1] = Line(kind="bullet", indent=prev.indent, text=f"{prev.text} {ln.text}".strip())
        else:
            merged.append(ln)

    flow = []
    for ln in merged:
        if ln.kind != "bullet":
            continue
        indent = max(0, ln.indent)
        left = 10 + indent * 10
        st = ParagraphStyle(
            name=f"bullet_i{indent}",
            parent=body,
            leftIndent=left,
            firstLineIndent=0,
            spaceBefore=0,
            spaceAfter=0,
        )

        txt = ln.text
        if ":" in txt:
            head, tail = txt.split(":", 1)
            if head and tail:
                p = Paragraph(f"<b>{escape_xml(head)}:</b>{escape_xml(tail)}", st, bulletText="•")
            else:
                p = Paragraph(escape_xml(txt), st, bulletText="•")
        else:
            p = Paragraph(escape_xml(txt), st, bulletText="•")
        flow.append(p)
    flow.append(Spacer(1, 2))
    return flow


def main() -> None:
    out = Path("/workspace/cheat_sheet_mc_qmc_sde_greeks.pdf")
    build_pdf(out)
    print(str(out))


if __name__ == "__main__":
    main()

