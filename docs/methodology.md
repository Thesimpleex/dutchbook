# Methodology

This note collects the derivations behind `dutchbook`. Notation: there are $`n`$ *basic events*
(single names such as `rain`, called atoms in the code) and $`k`$ distinct *worlds* (truth
assignments, merged when they agree on every formula), $`m`$ formulas
$`\varphi_1,\dots,\varphi_m`$, and the truth matrix $`W\in\{0,1\}^{k\times m}`$ with $`W_{wj}=1`$ iff
$`\varphi_j`$ is true in world $`w`$. A forecaster quotes probabilities $`q\in[0,1]^m`$; $`q_j`$ is the
price of a contract that pays $`1`$ if $`\varphi_j`$ is true. $`\Delta`$ is the probability simplex
over worlds.

Four results carry the package.

- **Dutch book theorem (de Finetti 1937).** Whoever is willing to buy or sell a one-unit bet
  on $`\varphi_j`$ at the price $`q_j`$ is exposed to a guaranteed loss exactly when the prices are
  not those of a probability measure. The proof is the separating hyperplane theorem.
- **Accuracy dominance (Joyce 1998; Predd et al. 2009).** A second route to the same
  conclusion without bets: for incoherent forecasts there is a coherent forecast that is closer
  to the truth in every possible world. The Euclidean projection is one.
- **Fundamental theorem of prevision (de Finetti 1974).** Coherent probabilities for some events
  constrain, without determining, the probability of others; the admissible values form an
  interval found by two linear programs.
- **Finance.** Replace bets at a forecaster's prices by positions at quoted prices: the Dutch
  book is a static arbitrage, the coherent polytope is the no-arbitrage price set, and the
  profit per unit of total stake is the size of the arbitrage.

## 1. Coherence and Dutch books

The **coherent polytope** is the set of probabilities that some probability measure over the
worlds induces,

```math
C=\{W^\top\lambda:\ \lambda\in\Delta\}=\operatorname{conv}\{W_{w\cdot}\}.
```

A bettor chooses stakes $`s\in\mathbb R^m`$ (positive: buy the contract from the forecaster at
price $`q_j`$; negative: sell it) and earns

```math
\pi_w(s)=\sum_j s_j\,(W_{wj}-q_j)\qquad\text{in world }w .
```

**Theorem (de Finetti 1937).** $`q\in C`$ if and only if there is no $`s`$ with $`\pi_w(s)>0`$ for
every world $`w`$.

*Proof.* If $`q=W^\top\lambda`$ then $`\sum_w\lambda_w\pi_w(s)=0`$ for every $`s`$, so some
$`\pi_w(s)\le0`$. If $`q\notin C`$, the separating hyperplane theorem gives $`s`$ with
$`s\cdot p>s\cdot q`$ for all $`p\in C`$ (in particular for every row of $`W`$), which is
$`\pi_w(s)=s\cdot W_{w\cdot}-s\cdot q>0`$ for every $`w`$. $`\square`$

### Pricing the book: LP duality

Positive profit can be scaled without bound, so the stakes are normalised in a norm. The
guaranteed profit per unit of stake norm is

```math
V_{\|\cdot\|}(q)=\max_{\|s\|\le1}\ \min_{w}\ \pi_w(s)
=\max_{\|s\|\le1}\ \min_{\lambda\in\Delta}\ s\cdot(W^\top\lambda-q).
```

The objective is bilinear in $`(s,\lambda)`$ and both sets are compact and convex, so the two
optimisations can be exchanged (von Neumann's minimax theorem):

```math
V_{\|\cdot\|}(q)=\min_{\lambda\in\Delta}\ \max_{\|s\|\le1}\ s\cdot(W^\top\lambda-q)
=\min_{p\in C}\ \|p-q\|_{*},
```

the distance from $`q`$ to the coherent polytope in the **dual norm**. Three choices are
implemented:

- total stake $`\|s\|_1\le1`$ (as in Andrews and Sarkar, 2026): profit equals the sup-norm
  distance $`\min_{p\in C}\|p-q\|_\infty`$;
- each stake $`\|s\|_\infty\le1`$: profit equals the $`\ell_1`$ distance;
- Euclidean stakes $`\|s\|_2\le1`$: profit equals the $`\ell_2`$ distance.

For the first two, `find_dutch_book` solves the bettor's LP directly (variables $`s`$ or
$`s=u-v`$, one constraint per distinct world, HiGHS) and `coherence_distance` solves the
distance LP in $`\lambda`$; the two are independent formulations whose optimal values agree to
machine precision. For the Euclidean norm the optimal stakes are the normalised projection
residual. With $`p^{\ast}`$ the Euclidean projection of $`q`$ onto $`C`$ and $`d=\|p^{\ast}-q\|_2`$,

```math
s^{\ast}=\frac{p^{\ast}-q}{d},\qquad
\pi_w(s^{\ast})=\frac{(p^{\ast}-q)\cdot(W_{w\cdot}-q)}{d}
=d+\frac{(p^{\ast}-q)\cdot(W_{w\cdot}-p^{\ast})}{d}\ \ge\ d ,
```

because $`(q-p^{\ast})\cdot(v-p^{\ast})\le0`$ for every $`v\in C`$ (the variational inequality that
characterises the projection).

The optimal LP multipliers on the world constraints form a probability measure $`\lambda^{\ast}`$
over worlds with $`\|W^\top\lambda^{\ast}-q\|_*=V(q)`$: a coherent forecast closest to $`q`$ in that
norm. It is unique for the Euclidean norm, but not in general for the other two.

### Elementary invariances (tested)

The guaranteed profit is unchanged by permuting formulas or worlds, and by replacing every
formula by its negation together with $`q\mapsto 1-q`$ (then $`W\mapsto 1-W`$). It is zero
exactly on $`C`$.

## 2. Coherentization

### Euclidean (Brier) projection

$`p^{\ast}=\arg\min_{p\in C}\|p-q\|_2^2`$ is computed with **Wolfe's min-norm-point algorithm**
(Wolfe 1976) applied to $`C-q`$. It needs only a linear minimisation oracle
$`g\mapsto\arg\min_{v\in\text{vertices}}\langle g,v\rangle`$. Each major cycle asks the oracle
for the vertex minimising $`\langle x,v-q\rangle`$ at the current point $`x=p-q`$ and stops when
the Frank-Wolfe gap

```math
\mathrm{gap}=2\Bigl(\|x\|^2-\min_v\langle x,v-q\rangle\Bigr)\ \le\ \text{tol}\qquad(\text{default }10^{-12}).
```

Otherwise the vertex joins the *corral*; minor cycles move to the minimum-norm point of the
affine hull of the corral (the bordered system
$`\bigl[\begin{smallmatrix}AA^\top&1\\1^\top&0\end{smallmatrix}\bigr]`$, non-singular exactly when the corral is affinely independent) and drop vertices whose
barycentric weight reaches zero. The algorithm terminates finitely in exact arithmetic. The
gap bounds the suboptimality, $`f(p)-f^{\ast}\le\mathrm{gap}`$ for $`f=\|p-q\|^2`$.

### KL (log score) projection

$`p^{\ast}=\arg\min_{p\in C}\sum_j \mathrm{KL}(p_j\|q_j)`$ with binary Kullback-Leibler divergences.
Because the log score of an exact $`0`$ or $`1`$ is infinite, $`q`$ is clipped to
$`[\varepsilon,1-\varepsilon]`$ ($`\varepsilon=10^{-6}`$). The objective is convex and smooth in
the relative interior, with a barrier at the boundary. The solver is **away-step
Frank-Wolfe** with exact line search: the directional derivative of $`f`$ along a segment is
monotone, so the line minimiser is the root of one scalar equation. It starts at the
barycentre of the extreme vertices along every coordinate (finite gradient), and stops when
the Frank-Wolfe gap $`\langle\nabla f(p),p-s\rangle`$ is at most $`10^{-10}`$; this is an upper
bound on $`f(p)-f^{\ast}`$ for any convex $`f`$. The guarantee below then compares with the *clipped*
forecasts: against an original forecast of exactly 0 or 1 it says nothing in the worlds where that
forecast is right.

### The accuracy-dominance certificate

Let $`D`$ be the Bregman divergence of an additive strictly proper scoring rule: the squared
Euclidean distance for the Brier score $`S(y,w)=\sum_j (y_j-W_{wj})^2`$, and the sum of binary
KL divergences for the log score. In both cases the score of a forecast in a world is the
divergence from the world's truth vector, $`S(y,w)=D(W_{w\cdot},y)`$ (Savage 1971; Predd et al.
2009). The **three-point identity** holds for every Bregman divergence:

```math
D(v,q)-D(v,p)-D(p,q)=\bigl\langle\nabla_pD(p,q),\,v-p\bigr\rangle .
```

At the minimiser $`p^{\ast}`$ of $`D(\cdot,q)`$ over the convex set $`C`$ the right-hand side is
non-negative for every $`v\in C`$ (first-order optimality). Taking $`v=W_{w\cdot}`$:

```math
S(q,w)-S(p^{\ast},w)\ \ge\ D(p^{\ast},q)\qquad\text{for every world }w .
```

For the Brier score this reads $`\mathrm{Brier}(q,w)-\mathrm{Brier}(p^{\ast},w)\ge\|p^{\ast}-q\|^2`$
(Joyce 1998; Predd et al. 2009). If $`q`$ is incoherent then $`D(p^{\ast},q)>0`$, so the repaired
vector is strictly more accurate **in every world**, whatever happens: the repair is free in
the sense that it uses no outcome data.

With an approximate minimiser $`p`$ the margin
$`S(q,w)-S(p,w)-D(p,q)=\langle\nabla_pD(p,q),W_{w\cdot}-p\rangle`$ is at least $`-\mathrm{gap}`$,
because $`\min_{v}\langle\nabla f(p),v-p\rangle=-\mathrm{gap}`$ is exactly the Frank-Wolfe
quantity the solver drives to zero. `dominance_certificate` therefore checks
$`\text{margin}\ge-\mathrm{gap}-10^{-9}`$ in every world it is given. On enumerated problems these are
all worlds. Above 16 basic events only the generated worlds are checked one by one; for the others
the same inequality applies, with a gap computed from a lower bound of the integer program over all
worlds (section 8). The improvement reported as certain is then $`D(p,q)-\mathrm{gap}`$.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="figures/geometry-of-dominance-dark.png">
  <img alt="Forecasts of A and not A: the repaired forecast (0.5, 0.5) lies in the area that is closer to both worlds than (0.9, 0.9)" src="figures/geometry-of-dominance-light.png" width="560">
</picture>

*The picture for $`A`$ and $`\neg A`$. The two squares are the worlds, the black segment is the
coherent set, and the red area contains the forecasts closer than $`q=(0.9,0.9)`$ to both worlds.
The projection $`(0.5,0.5)`$ lies in it.*

**The guarantee concerns the whole vector.** It does not say that every sub-block improves.
Example: $`q=(0.9,0.9)`$ for the formulas $`A,\neg A`$ projects to $`(0.5,0.5)`$. The total Brier
score falls from $`0.82`$ to $`0.50`$ if $`A`$ is true, but the first coordinate alone worsens from
$`(0.9-1)^2=0.01`$ to $`(0.5-1)^2=0.25`$. The same happens on ForecastBench: the Brier score of
the four joint cells alone is not guaranteed to fall (it does so on average, and `results.json`
reports the share of tuples where it rises).

## 3. Coherent extension bounds

For coherent $`q`$ on $`\varphi_1,\dots,\varphi_m`$ and a further formula $`\psi`$ with truth vector
$`t\in\{0,1\}^k`$ over the worlds, de Finetti's fundamental theorem of prevision says the
values of $`P(\psi)`$ that keep the enlarged system coherent form the interval
$`[\min_\lambda t^\top\lambda,\ \max_\lambda t^\top\lambda]`$ over $`\{\lambda\in\Delta:\ W^\top\lambda=q\}`$, two
linear programs. Examples checked in the tests:

- Modus ponens. With $`P(A)=a`$ and $`P(A\wedge B)=a\,P(B\mid A)`$, the interval for $`B`$ is
  $`[\,a\,P(B\mid A),\ a\,P(B\mid A)+1-a\,]`$.
- Fréchet bounds. $`\max(0,a+b-1)\le P(A\wedge B)\le\min(a,b)`$ and
  $`\max(a,b)\le P(A\vee B)\le\min(1,a+b)`$.

### Conditional forecasts

A forecast $`q_j`$ for "$`E_j`$ given $`H_j`$" prices a bet that pays $`\mathbb 1[E_j]-q_j`$ if $`H_j`$ happens and
is called off otherwise. Coherence is checked by the sequence of linear programs of Coletti and
Scozzafava and of Gilio: find a probability measure under which every bet is fair; if none exists the
bets form a Dutch book; otherwise repeat with the bets whose condition has probability zero under
every such measure. The tolerance `tol` matters when conditions have a tiny probability. A condition
that background knowledge or logic excludes is an error, because the conditional probability is then
undefined.

## 4. Background knowledge

Statements that hold for certain ("exactly one candidate wins", "the title implies the final")
restrict the worlds. Let $`K`$ be the set of statements and $`W^K`$ the rows of $`W`$ that belong to
worlds in which all of them are true. The coherent set becomes

```math
C_K=\operatorname{conv}\{W^K_{w\cdot}\}\subseteq C ,
```

and every result of sections 1 to 3 holds with $`C_K`$ in place of $`C`$, because the proofs use
only that the coherent set is the convex hull of finitely many truth vectors. In particular

- a Dutch book wins in every *admissible* world, and forecasts that are coherent without $`K`$
  can be incoherent with it;
- the repaired forecasts are better **in every admissible world, and only there**. In an
  excluded world the score can get worse. Example: $`q=(0.6,0.4)`$ for $`A,B`$ with the knowledge
  $`A\rightarrow B`$ is repaired to $`(0.5,0.5)`$. The Brier score falls from $`0.52`$ to $`0.50`$ in the
  admissible worlds $`AB`$ and $`\neg A\neg B`$ and from $`0.72`$ to $`0.50`$ in $`\neg A B`$, but rises
  from $`0.32`$ to $`0.50`$ in the excluded world $`A\neg B`$. If the knowledge is wrong, the guarantee
  is void.

If no world satisfies $`K`$, there is no coherent forecast at all. This is reported as an error
together with an irreducible contradictory subset of the statements, found by the deletion
filter of section 6.

With enumeration the excluded rows are dropped. In the integer program of section 8 every
statement is fixed to true, and "exactly one" and "at most one" become the linear constraints
$`\sum_i y_i=1`$ and $`\sum_i y_i\le1`$. The same oracle serves column generation and the projections,
so knowledge works in all three.

## 5. Quotes with a bid and an ask

Let every event have a bid $`b_j`$ and an ask $`a_j`$ with $`0\le b_j\le a_j\le1`$. The bettor buys
$`u_j\ge0`$ contracts at the ask and sells $`v_j\ge0`$ at the bid. A missing bid is equivalent to
$`b_j=0`$ and a missing ask to $`a_j=1`$, since selling at 0 or buying at 1 never gains anything. The
payoff in world $`w`$ is

```math
\pi_w(u,v)=\sum_j u_j\,(W_{wj}-a_j)+v_j\,(b_j-W_{wj}) .
```

**Theorem.** The largest guaranteed profit per unit of total stake is

```math
V=\max_{\substack{u,v\ge0\\ \sum_j(u_j+v_j)\le1}}\ \min_w\ \pi_w(u,v)
=\min_{p\in C}\ \max_j\ \max(b_j-p_j,\ p_j-a_j,\ 0) .
```

*Proof.* The payoff is affine in the row $`W_{w\cdot}`$, so the minimum over worlds equals the
minimum of $`f(u,v,p)=\sum_j u_j(p_j-a_j)+v_j(b_j-p_j)`$ over $`p\in C`$. For fixed $`p`$ the function $`f`$
is linear in $`(u,v)`$, for fixed $`(u,v)`$ it is affine in $`p`$, and both sets are convex and compact,
so maximum and minimum can be exchanged. For fixed $`p`$ a linear function on
$`\{u,v\ge0,\ \sum(u+v)\le1\}`$ attains its maximum at the origin or at a unit vector, which gives
$`\max_j\max(p_j-a_j,\ b_j-p_j,\ 0)`$. $`\square`$

`audit` solves the left-hand side as a linear program in $`(u,v)`$ and the right-hand side as one in
$`\lambda`$. Three consequences:

- **No sure profit.** $`V=0`$ exactly when $`C`$ meets the box $`B=\prod_j[b_j,a_j]`$, that is, when some
  coherent forecast respects all quotes. Walley (1991) calls this *avoiding sure loss*. The
  verdict for quotes is therefore "no Dutch book" and not "coherent", a word that Walley reserves
  for quotes that are also as tight as possible (the tightest quotes below).
- **Point forecasts.** For $`a=b=q`$ the right-hand side is $`\min_{p\in C}\|p-q\|_\infty`$, the result of
  section 1, and the package uses the program of section 1 in that case.
- **Widening.** Replacing every quote by $`[b_j-t,\,a_j+t]`$ reduces the profit to $`\max(V-t,0)`$. So
  $`V`$ is also the smallest uniform widening that removes the Dutch book.

The other stake norms work the same way: $`V`$ is the distance from $`C`$ to $`B`$ in the dual norm.

**Tightest quotes.** If $`V=0`$, the sharpest prices implied by all quotes together are

```math
b^{\ast}_j=\min_{p\in C\cap B}p_j,\qquad a^{\ast}_j=\max_{p\in C\cap B}p_j ,
```

the *natural extension* of Walley (1991); two linear programs per event, solved by column
generation (section 8) when there are more than 256 distinct worlds. They satisfy
$`b_j\le b^{\ast}_j\le a^{\ast}_j\le a_j`$, and applying the operation twice changes nothing. A
quote strictly wider than $`[b^{\ast}_j,a^{\ast}_j]`$ gives no sure profit, but a combination of
the other contracts offers at least the same payoff at a better price. If $`V>0`$ the set
$`C\cap B`$ is empty; the quotes are then first widened by $`V`$. That is a convention: it moves
all quotes by the same amount, unlike the Euclidean repair of point forecasts.

**Limits.** The total stake counts contracts of payoff 1, not money. Fees and the size available at a
price are not modelled. A bid above the ask of the same quote is rejected as an input error; prices of
two venues can be entered as two forecasts of the same event.

## 6. Minimal conflicts

If a set of forecasts is incoherent, so is every larger one: dropping coordinates maps the coherent
set of the larger system onto that of the smaller one. The **deletion filter** uses this. It goes
through the forecasts, drops one, and keeps it out if the rest is still incoherent (one linear program
per test). It starts from the forecasts that an optimal Dutch book bets on, which are incoherent on
their own. The result is an *irreducible infeasible subset*: incoherent, while every proper subset is
coherent.

It is minimal by inclusion, not by count: another conflict with fewer forecasts can exist, and
forecasts outside the subset can be part of further conflicts. Which one is found depends on the order.
Each step drops the forecast whose removal leaves the largest guaranteed profit, so that a
conflict of substance is found before one that only stems from rounding (beyond 16 basic events:
the smallest stake first). The stated profit is that of the subset alone.

## 7. Weighted repair

With weights $`\omega_j>0`$ the repair minimises $`D_\omega(p,q)=\sum_j\omega_j(p_j-q_j)^2`$. This is the
Bregman divergence of the weighted Brier score $`S_\omega(y,w)=\sum_j\omega_j(y_j-W_{wj})^2`$, so the
argument of section 2 applies unchanged:

```math
S_\omega(q,w)-S_\omega(p^{\ast},w)\ \ge\ D_\omega(p^{\ast},q)\qquad\text{for every world }w .
```

**The guarantee is about the weighted score only.** The unweighted score can rise in some world; on
1,000 random instances with weights between 0.1 and 10 it did so in 303. Only ratios of weights matter.
Weights of one take the unweighted code path and give identical results. The projection is computed by
Wolfe's algorithm in the coordinates $`\sqrt{\omega_j}\,p_j`$.

Weights are not offered for the log score. The weighted optimum can lie closer to 0 or 1 than double
precision can represent, and the certificate then fails.

## 8. Column generation for many events

Worlds are listed for up to 16 basic events by default and for at most 22. Beyond that,
`find_dutch_book_cg` keeps a restricted
master LP over a growing set of worlds. With master stakes $`s`$, the **pricing problem**
$`\min_w\,s\cdot(W_{w\cdot}-q)`$ is a mixed-integer program: one binary variable per basic
event and per subformula, linked by the standard encodings

```math
y=l\wedge r:\ y\le l,\ y\le r,\ y\ge l+r-1;\qquad
y=l\vee r:\ y\ge l,\ y\ge r,\ y\le l+r;
```
```math
y=\neg a:\ y=1-a;\qquad
y=(l\leftrightarrow r):\ y\le1\mp(l-r),\ y\ge l+r-1,\ y\ge1-l-r .
```

The master value is an **upper** bound on the guaranteed profit (fewer worlds). The master stakes are
feasible for the full problem, so a lower bound of $`\min_w s\cdot(W_{w\cdot}-q)`$ over all worlds is a
**lower** bound on it, and that is the profit reported. The loop stops when the two meet. The same
oracle serves the Wolfe and Frank-Wolfe projections and the programs for the tightest quotes.

**What the lower bound rests on.** The solver (HiGHS) works with absolute tolerances: it accepts a
world whose value is up to $`10^{-6}`$ above the smallest, and then reports that value as its own
bound. A direction with small entries is lost in them. The oracle therefore

- scales every direction $`g`$ to a largest entry of $`10^6`$ before it calls the solver;
- evaluates the returned world with the formulas themselves, including the background knowledge;
- takes the dual bound of the solver as the lower bound, less what the tolerances allow: $`10^{-6}`$
  for optimality, and the dual tolerance $`10^{-7}`$ for every variable and for every constraint,
  there times the range that its left side can cover. In the units of $`g`$ the allowance is between
  about $`10^{-12}`$ and $`10^{-10}`$ times $`\max_j|g_j|`$;
- returns 0 for the direction $`g=0`$, the one at which coherent forecasts end.

The gap of the projections contains the same allowance. The bounds hold as long as the solver keeps
its tolerances; they are not proofs in exact arithmetic. Versions before 0.2.0 did not scale, and
reported Dutch books against coherent forecasts for Euclidean stakes (see the
[changelog](../CHANGELOG.md)).

On one real question graph the HiGHS version bundled with SciPy 1.18 returned a suboptimal vertex,
flagged optimal, with presolve switched on. The oracle therefore runs with presolve off, and the
instance is kept as a regression test (`tests/data/milp_presolve_regression.json`). The oracle can be
slow for formula sets with deeply nested connectives.

## 9. Pairwise question graphs: local and global coherence

Take questions as nodes and, for every pair, the four joint cells as an edge, with one marginal
per node shared by all its edges. *Local* coherence audits each pair (two marginals and four
cells) separately; *global* coherence audits the whole system against one joint distribution.

- On a **forest** local coherence implies global coherence: pairwise tables that agree on
  their shared marginals glue along a tree into one joint distribution.
- With a **cycle** it fails: three events with all three pairs "always different" are
  pairwise coherent, but an odd cycle cannot be properly 2-coloured, so a Dutch book exists.

**Experiment on ForecastBench graphs.** For one model configuration, round and resolution date,
the tuples form such a graph (questions as nodes, tuples as edges, marginals shared). To isolate
global effects every edge table is replaced by the closest joint table with the model's own
marginals: the joint tables with marginals $`a,b`$ are the one-parameter family
$`(t,\ a-t,\ b-t,\ 1-a-b+t)`$ with $`t\in[\max(0,a+b-1),\min(a,b)]`$, and the Euclidean distance
to the elicited cells is minimised in closed form and clipped to that interval. Each pair is then
coherent and the pairs agree on marginals, so incoherence of a tree is impossible and any
incoherence of a component with a cycle is global. Components of at most 10 questions are
enumerated, larger ones (up to 30, a runtime cap recorded in `results.json`) use column
generation.

A book against one pair is a book against the whole system (same stakes, zeros elsewhere), so
the global profit is never below the largest local profit. Components of the graph are
independent and the sup-norm distance to a product of polytopes is the maximum of the
component distances.

## 10. The ForecastBench audit

**Data.** The processed forecast sets of ForecastBench (Karger et al. 2025), CC BY-SA 4.0,
downloaded at run time into `data/raw/` and pinned in `docs/results.json` by URL, ETag, size,
SHA-256 and download date. The results rest on the snapshot of 2026-10-03; the public
archive as of 2026-12-26 has other contents, see
[what the current download reproduces](forecastbench.md#what-the-current-download-reproduces).
Rounds up to 2025-08-31 contain *combination questions*: for a pair of binary questions
$`(A,B)`$ and a resolution date, the four joint cells
$`A\wedge B,\ A\wedge\neg B,\ \neg A\wedge B,\ \neg A\wedge\neg B`$, each a separate forecast.
Together with the forecasts for $`A`$ and $`B`$ themselves (the same questions and resolution
date) this gives the six formulas $`A,\ B,\ A\wedge B,\ A\wedge\neg B,\ \neg A\wedge B,\ \neg A\wedge\neg B`$
over two basic events, four worlds.

**Tuple construction.** A tuple needs all four cells and both marginals, none imputed by the
benchmark (imputed values are a default filled in for a failed model response). Tuples with
missing marginals or incomplete cells are dropped; the counts are in `results.json` under
`extraction`. A tuple is *resolved* if all six events are resolved to $`0`$ or $`1`$; the realised
world is then the cell resolved to $`1`$, and the marginals' resolutions are consistent with it
for every resolved tuple.

**Model configurations.** The unit is a *configuration*: model plus prompt variant (zero shot,
scratchpad, with news, with freeze values, and so on), as named by the benchmark. With freeze
values the prompt states the market or data value on the day the question set was fixed. One
configuration, `claude-3-5-haiku-20241022`, has joint cells equal to the products of the
marginals in every tuple (derived under independence rather than elicited) and is excluded
from model summaries because its coherence holds by construction. The benchmark's own
constant, random and naive baselines are reported separately as references.

**Metrics per tuple.**

1. *Guaranteed arbitrage per unit of total stake*: the sup-norm distance to the coherent
   polytope, an exact LP.
2. *Renormalisation baseline*: rescale the four joint cells to sum to one, keep the marginals,
   and recompute. This removes the part of the incoherence that arises mechanically when each
   cell is forecast in its own prompt. Because the marginals were also elicited in separate
   prompts, what remains is robust to the sum-to-one artefact but not to every elicitation
   artefact.
3. *Brier projection* and the per-world dominance margins in all four worlds, for every tuple
   whether resolved or not.
4. On resolved tuples, the Brier score (mean squared error over the six coordinates) as
   elicited, after the Brier projection and after renormalisation, and the same for the
   four joint cells alone.

**Materiality.** Forecasts carry at most a few decimals; a forecast vector that is coherent
before rounding to $`d`$ decimals lies within $`0.5\cdot10^{-d}`$ of the polytope in the sup norm,
so almost every tuple is formally incoherent. The headline therefore also reports the share of
tuples with guaranteed profit of at least 1%, 5% and 10% per unit of stake. Because forecasts are
round numbers, thousands of tuples lie exactly on a threshold, and the solver returns their profit with
an error of about $`10^{-17}`$ in either direction. A profit counts as at least $`t`$ when it is at least
$`t-10^{-9}`$, so that all of them are included. Shares below a value are the complement.

**Uncertainty.** Pooled statistics carry 95% percentile intervals from a bootstrap over
question pairs (1,000 resamples, seed in `results.json`), because the same pair is forecast by
many configurations and in several rounds. Model configurations are not weighted: configurations
with more tuples count more in pooled numbers, and per-configuration rows are in `results.json`.

## 11. Validation

`scripts/validation_experiments.py` reruns the invariants on 2,000 seeded random instances and
writes the extremes to `results.json`; the test suite checks the same invariants on smaller
samples and adds textbook cases (a forecaster who prices $`A`$ and $`\neg A`$ at $`0.6`$ each, the
Linda conjunction fallacy, modus ponens bounds).

- LP strong duality for all three stake norms: the primal and the dual program of the package, and a
  nonlinear solver.
- Euclidean projection: exact support enumeration of the quadratic program.
- Projection optimality: the variational inequality over every world and the Frank-Wolfe gap.
- Brier and log dominance: per-world margin at least $`-\mathrm{gap}`$ on random instances and on
  all ForecastBench tuples.
- KL projection: first-order optimality over every world and a generic nonlinear solver.
- Extension bounds: modus ponens and Fréchet closed forms.
- Column generation: enumeration on up to 16 basic events; with background knowledge also a separately
  written linear program over truth tables from plain Python.
- Generated worlds (17 to 25 basic events): independent events, which are always coherent and must not
  be moved by a repair, and mutually exclusive outcomes, for which profit and tightest quotes have
  closed forms.
- Quotes: enumeration of all basic solutions of the distance program, a bisection solution for
  mutually exclusive outcomes, and for bid equal to ask the program for single forecasts.
- Tightest quotes: enumeration of all basic solutions.
- Minimal conflicts: every part with one forecast fewer is tested again with the separately written
  program.
- Weighted repair: the margin in the weighted score in every world.

The extremes for the last four, for background knowledge and for generated worlds come from
`scripts/extension_experiments.py` (section `extensions` of `results.json`, with its own metadata).

## 12. What is standard and what is new here

Standard, and not claimed as new: de Finetti's Dutch book theorem and fundamental theorem of
prevision, LP duality, avoiding sure loss and natural extension (Walley), the deletion filter for
irreducible infeasible subsets, Wolfe's algorithm, Frank-Wolfe methods, the accuracy-dominance
theorem of Joyce and of Predd et al., the sequence of linear programs for conditional coherence
(Coletti and Scozzafava; Gilio), and the sup-norm arbitrage measure of Andrews and Sarkar, which is
the special case `stake_norm="l1"`.

What this repository adds is an open, tested implementation that is general (any propositional
formulas, background knowledge, quotes, three stake norms, Brier and log projections, extension
bounds, called-off bets, graphs of pairwise forecasts), exact (linear-programming and duality-gap
certificates, not heuristics), scalable beyond enumeration (column generation with an integer program,
cross-checked against enumeration), and corrective (the dominance certificate per world). The
ForecastBench audit, the renormalisation baseline and the local-versus-global analysis of its question
graphs are new empirical work built on it, subject to the limitations stated there. Related work on
consistency checks for language-model forecasters: Paleka et al. (2024).

Not included: prediction-market adapters, elicitation of models through any API, MaxSAT backends.

## References

- Andrews, I. and Sarkar, S. (2026). *Dutch Books for Language Models*. arXiv:2609.02797.
- de Finetti, B. (1937). La prévision: ses lois logiques, ses sources subjectives. *Annales de
  l'Institut Henri Poincaré* 7, 1-68.
- de Finetti, B. (1974). *Theory of Probability*, vol. 1. Wiley.
- Joyce, J. M. (1998). A nonpragmatic vindication of probabilism. *Philosophy of Science* 65(4),
  575-603.
- Karger, E., Bastani, H., Yueh-Han, C., Jacobs, Z., Halawi, D., Zhang, F. and Tetlock, P. E.
  (2025). ForecastBench: A dynamic benchmark of AI forecasting capabilities. *ICLR 2025*.
- Paleka, D., Sudhir, A. P., Alvarez, A., Bhat, V., Shen, A., Wang, E. and Tramèr, F. (2024).
  *Consistency Checks for Language Model Forecasters*. arXiv:2412.18544.
- Predd, J. B., Seiringer, R., Lieb, E. H., Osherson, D. N., Poor, H. V. and Kulkarni, S. R.
  (2009). Probabilistic coherence and proper scoring rules. *IEEE Transactions on Information
  Theory* 55(10), 4786-4792.
- Savage, L. J. (1971). Elicitation of personal probabilities and expectations. *Journal of the
  American Statistical Association* 66(336), 783-801.
- Walley, P. (1991). *Statistical Reasoning with Imprecise Probabilities*. Chapman and Hall.
- Wolfe, P. (1976). Finding the nearest point in a polytope. *Mathematical Programming* 11,
  128-149.
