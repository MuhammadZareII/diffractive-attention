# Can a D²NN Approximate Attention?

## Mathematical bottlenecks, optical attention-like behavior, and a decisive digital experiment

---

## Purpose of this document

This document collects and organizes the full discussion up to this point around three questions:

1. **Why is general attention difficult to implement using a D²NN-like optical system?**
2. **Can the same optical system still produce attention-like behavior without internally imitating \(Q\), \(K\), and \(V\)?**
3. **What experiment can decisively test whether a trained attention layer can be approximated by the function class naturally available to the optical system?**

The goal is not to force a universality theorem and not to claim that a complete Transformer can be reproduced optically. The goal is to identify the exact mathematical function class of the proposed optical architecture, compare it with attention, and determine whether a useful approximation exists on real trained-model data.

---

# 1. Physical system and assumptions

We begin by stating the physical assumptions as strictly as possible.

## 1.1 Input token encoding

A prompt contains tokens

\[
x_1,x_2,\ldots,x_T.
\]

Each token is assigned a carrier frequency

\[
f_1,f_2,\ldots,f_T,
\]

or angular frequencies

\[
\omega_j=2\pi f_j.
\]

The source generates one optical or electromagnetic field per token:

\[
E_{\mathrm{in}}(\mathbf r,t)
=
\sum_{j=1}^{T}
u_j(\mathbf r)e^{-i\omega_jt},
\]

where \(u_j(\mathbf r)\) is the spatial field encoding of token \(x_j\).

In vector notation, after spatial sampling, the token field may be written as

\[
u_j=Cx_j,
\]

where \(C\) is a linear input encoder. The full prompt can be stacked into one vector:

\[
X=
\begin{bmatrix}
x_1\\
x_2\\
\vdots\\
x_T
\end{bmatrix}.
\]

The important restriction is:

> We do not precompute \(Q\), \(K\), \(V\), key–value products, attention scores, role-specific frequencies, or role-specific polarizations before injecting the prompt.

We only send the token field.

---

## 1.2 Three mask classes

The network may contain three types of phase masks.

### Type 1: fixed masks

These are fabricated or permanently programmed:

\[
M_\ell^{(1)}(\mathbf r)
=
e^{i\phi_\ell(\mathbf r)}.
\]

They perform fixed linear transformations of the field.

### Type 2: prompt-configurable masks

These may be configured once per prompt:

\[
M_\ell^{(2)}(\mathbf r;\mathcal P)
=
e^{i\phi_\ell(\mathbf r;\mathcal P)}.
\]

The intended argument was that they could be configured while the prompt field is being generated, avoiding additional dead time.

However, there is a strict conceptual issue:

> If the prompt-dependent mask configuration must first be calculated by electronics, then the difficult prompt computation has merely been moved outside the optical processor.

Therefore, prompt-configurable masks are only genuinely interesting under the no-electronic-computation rule if the prompt can physically write or alter the mask through an optical or material mechanism.

### Type 3: autonomous time-varying masks

These masks vary according to a predetermined clock:

\[
M_\ell^{(3)}(\mathbf r,t)
=
e^{i\phi_\ell(\mathbf r,t)}.
\]

For example, a sawtooth voltage could drive a varactor and shift the resonance frequency of a plane.

A time-varying linear mask can generate frequency sidebands and mix frequency channels. Nevertheless, as long as its state is not controlled by the signal itself, it is still a **linear time-varying system**.

It can enlarge the linear mode space, but it does not by itself generate signal-dependent multiplication.

---

## 1.3 Linear propagation

Free-space propagation, phase modulation, linear dispersion, resonant filtering, and predetermined time modulation are all linear in the input field.

In a sufficiently large basis containing:

- spatial samples,
- token frequencies,
- any generated sidebands,
- possibly multiple time samples,

the complete optical field transformation can be written as

\[
Z=LX.
\]

Here \(L\) may be a very large complex matrix, but the output field is still first-order in \(X\).

Network depth and the number of trainable phase features increase the range of linear operators \(L\) that can be approximated. They do not change the polynomial order of the field with respect to the input.

---

## 1.4 Final detector

At detector \(m\), the field can be written as

\[
e_m(t)=\ell_m(t)^\dagger X.
\]

A square-law detector measures

\[
i_m(t)=|e_m(t)|^2.
\]

Therefore,

\[
i_m(t)
=
X^\dagger
\ell_m(t)\ell_m(t)^\dagger
X.
\]

If the detector current is Fourier analyzed at a beat frequency \(\Omega\), then the complex beat coefficient is also quadratic:

\[
b_{m,\Omega}
=
X^\dagger Q_{m,\Omega}X.
\]

Thus, under the strict architecture of one linear optical system followed by final square-law detection, the natural output class is

\[
\boxed{
F_{\mathrm{opt}}(X)
=
\left\{
X^\dagger Q_cX
\right\}_{c=1}^{C}.
}
\]

The matrices \(Q_c\) encode the total effect of:

- all masks,
- diffraction,
- frequency allocation,
- detector position,
- beat-frequency selection,
- and coherent summation.

The optical system may have many degrees of freedom in choosing \(Q_c\), but its outputs remain quadratic functions of the original token fields.

---

## 1.5 Direct intensity versus beat phasor versus beat power

Three detector outputs must be distinguished.

### Direct detector intensity

\[
I_c=X^\dagger Q_cX.
\]

This is quadratic.

### Complex beat amplitude

With coherent I/Q demodulation, one may recover

\[
B_c=X^\dagger Q_cX,
\]

including sign or complex phase information.

This is also quadratic.

### Beat power or envelope power

If only the magnitude of the beat coefficient is measured,

\[
P_c
=
\left|
X^\dagger Q_cX
\right|^2.
\]

This is fourth-order in \(X\), but it is a highly restricted fourth-order function: the absolute square of a quadratic form.

It is not an arbitrary fourth-order polynomial.

---

## 1.6 Optional reference field

If a fixed reference field \(r_c\) is added,

\[
I_c
=
\left|
r_c+\ell_c^\dagger X
\right|^2,
\]

then the output contains:

- a constant term,
- linear terms in \(X\),
- quadratic terms in \(X\).

Equivalently, augment the input:

\[
\tilde X=
\begin{bmatrix}
1\\
X
\end{bmatrix},
\]

so the result remains a quadratic form:

\[
I_c=\tilde X^\dagger \tilde Q_c\tilde X.
\]

This is useful experimentally because the best optical surrogate may need a constant or linear component in addition to pairwise interactions.

---

# 2. What a D²NN naturally does well

A D²NN naturally performs linear transformations of fields:

\[
x\longrightarrow Hx.
\]

With interference and square-law detection, it also naturally produces pairwise correlations.

Suppose two fields are transformed as

\[
q'=H_Qq,
\qquad
k'=H_Kk.
\]

Their interference can produce a beat phasor proportional to

\[
{q'}^\dagger k'
=
q^\dagger H_Q^\dagger H_Kk.
\]

Defining

\[
M=H_Q^\dagger H_K,
\]

the score becomes

\[
s=q^\dagger Mk.
\]

Therefore, an optical network can naturally produce a learned bilinear similarity, not merely the ordinary dot product.

If only beat power is measured, the observable becomes

\[
|q^\dagger Mk|^2.
\]

This supports:

- learned similarity search,
- correlation,
- associative retrieval,
- nearest-neighbor matching,
- template matching,
- prompt-dependent ranking,
- pairwise contextual features.

The hard part begins after the score has been obtained.

---

# 3. Why general attention is difficult

## 3.1 Standard single-head attention

Given hidden states

\[
H=
\begin{bmatrix}
h_1\\
h_2\\
\vdots\\
h_T
\end{bmatrix},
\]

one attention head computes

\[
Q=HW_Q,
\qquad
K=HW_K,
\qquad
V=HW_V.
\]

For query position \(i\),

\[
q_i=W_Qh_i,
\qquad
k_j=W_Kh_j,
\qquad
v_j=W_Vh_j.
\]

The attention scores are

\[
s_{ij}
=
\frac{q_i^\dagger k_j}{\sqrt{d_h}}.
\]

Softmax attention weights are

\[
\alpha_{ij}
=
\frac{
e^{s_{ij}}
}{
\sum_{\ell=1}^{T}e^{s_{i\ell}}
}.
\]

The output is

\[
y_i
=
\sum_{j=1}^{T}
\alpha_{ij}v_j.
\]

The key operation is therefore

\[
\boxed{
\text{similarity score}
\times
\text{corresponding value}.
}
\]

---

## 3.2 The score–value multiplication problem

Ignoring softmax and normalization, unnormalized dot-product attention is

\[
y_i
=
\sum_j
(q_i^\dagger k_j)v_j.
\]

The optical detector can naturally provide

\[
q_i^\dagger k_j
\]

or

\[
|q_i^\dagger k_j|^2.
\]

But attention requires the score to control the corresponding value field:

\[
(q_i^\dagger k_j)v_j.
\]

A fixed linear phase mask cannot do this because its transformation does not depend on the score.

A predetermined clock-driven mask also cannot do it because its modulation is determined by the clock, not by the signal-dependent value of \(q_i^\dagger k_j\).

---

## 3.3 Polynomial-order view

This becomes especially clear when attention is written as a function of the original hidden states.

Let

\[
A=W_Q^\dagger W_K,
\qquad
B=W_V.
\]

For one query \(h_q\) and one context token \(h_j\),

\[
(q^\dagger k_j)v_j
=
(h_q^\dagger Ah_j)Bh_j.
\]

For output coordinate \(c\), let \(b_c^\dagger\) be row \(c\) of \(B\). Then

\[
y_{j,c}
=
(h_q^\dagger Ah_j)
(b_c^\dagger h_j).
\]

In component form, this contains monomials such as

\[
h_{q,a}^*
h_{j,b}
h_{j,c}.
\]

This is third-order in the original hidden-state variables.

A linear optical network followed by one square-law detector only provides monomials of the form

\[
X_a^*X_b.
\]

Those are second-order.

Therefore:

\[
\boxed{
\text{general unnormalized attention is cubic in the raw hidden states,}
}
\]

whereas

\[
\boxed{
\text{the strict D²NN-plus-detector system is quadratic.}
}
\]

---

## 3.4 Scalar example

Let all projections be identities and consider one query \(q\) and one context token \(x\):

\[
k=x,\qquad v=x.
\]

Unnormalized attention becomes

\[
y=q^*x^2.
\]

A quadratic detector can produce terms such as

\[
|q|^2,
\qquad
|x|^2,
\qquad
q^*x,
\qquad
qx^*.
\]

It cannot exactly produce

\[
q^*x^2
\]

on a general continuous domain.

This is the simplest mathematical statement of the missing interaction order.

---

## 3.5 Intensity encoding makes the order higher

Suppose the desired optical output is not the complex attention vector \(y\), but its intensity:

\[
I_y=|y|^2.
\]

If

\[
y=q^*x^2,
\]

then

\[
|y|^2
=
|q|^2|x|^4.
\]

This is sixth-order in the original fields.

A beat-power output of the form

\[
|X^\dagger QX|^2
\]

is fourth-order, so even beat power does not generally reproduce intensity-coded attention.

---

## 3.6 Softmax is even less compatible with a finite-order quadratic system

Softmax attention contains

\[
e^{q^\dagger k}.
\]

Its series expansion is

\[
e^{q^\dagger k}
=
1
+
q^\dagger k
+
\frac{(q^\dagger k)^2}{2!}
+
\frac{(q^\dagger k)^3}{3!}
+\cdots.
\]

This contains interactions of arbitrarily high order.

Normalized attention is also a rational function:

\[
y(q)
=
\frac{
\sum_j
e^{q^\dagger k_j}v_j
}{
\sum_j
e^{q^\dagger k_j}
}.
\]

Therefore, exact general softmax attention is much further from the quadratic optical function class than unnormalized linear attention.

---

## 3.7 The key–value lift

Unnormalized attention can be rewritten to expose exactly what is missing.

For output coordinate \(c\),

\[
(h_q^\dagger Ah_j)
(b_c^\dagger h_j)
\]

can be written as

\[
h_q^\dagger
M_c
(h_j\otimes h_j),
\]

for a suitable matrix \(M_c\).

Define the lifted context feature

\[
\psi(h_j)=h_j\otimes h_j.
\]

Then the attention contribution is bilinear between

\[
h_q
\quad\text{and}\quad
\psi(h_j).
\]

Therefore:

\[
\boxed{
\text{general unnormalized attention becomes bilinear if the context supplies second-order features.}
}
\]

But the strict D²NN cannot generate

\[
h_j\otimes h_j
\]

from \(h_j\) using only linear phase masks.

So the missing object is not merely the scalar score. It is the nonlinear key–value binding or quadratic token lift.

---

# 4. Why several initially attractive solutions fail

## 4.1 Frequency-selective spatial routing cannot be assumed

It was initially tempting to assign each token a frequency and assume the network could route frequency \(f_j\) to a specific detector or value region.

A shared diffractive stack implements

\[
u_j^{\mathrm{out}}
=
H(f_j)u_j^{\mathrm{in}}.
\]

For closely spaced token frequencies,

\[
H(f_i)\approx H(f_j).
\]

Therefore, arbitrary routing such as

\[
f_1\rightarrow R_1,
\qquad
f_2\rightarrow R_2,
\]

cannot be assumed unless the hardware deliberately includes strong dispersion, resonances, or another wavelength-selective mechanism.

Frequency can naturally provide:

- token identity,
- beat-frequency separation,
- pair labeling.

It should not automatically be treated as a spatial-routing control.

---

## 4.2 \(Q\), \(K\), and \(V\) are not separately prepared inputs

Another tempting assumption was to imagine three separate physical fields:

\[
Q,\qquad K,\qquad V,
\]

with separate frequencies, directions, polarizations, or spatial ports.

Under the actual system rules, only the token field is injected.

A D²NN could linearly map one token to different output subspaces:

\[
x_j
\longrightarrow
\begin{bmatrix}
W_Qx_j\\
W_Kx_j\\
W_Vx_j
\end{bmatrix}.
\]

However, those are not independently prepared beams. They are components of the same linearly transformed field and retain the same token frequency unless an explicit frequency-conversion mechanism exists.

Therefore, a nonlinear medium cannot simply be told which part is \(Q\), which is \(K\), and which is \(V\).

---

## 4.3 Third-order nonlinearity does not immediately solve attention

A third-order material can produce terms schematically resembling

\[
E_1E_2^*E_3.
\]

It was tempting to identify

\[
E_1=Q,
\qquad
E_2=K,
\qquad
E_3=V
\]

and claim that the material generates

\[
QK^*V.
\]

There are several problems.

### Same token frequency

For token \(j\), linearly generated \(K_j\) and \(V_j\) remain at the same frequency \(\omega_j\).

The desired term

\[
QK_j^*V_j
\]

returns to the query frequency:

\[
\omega_q-\omega_j+\omega_j
=
\omega_q.
\]

This preserves the correct token association. Cross-token terms

\[
QK_j^*V_\ell
\]

generally appear at

\[
\omega_q-\omega_j+\omega_\ell,
\]

and may be filtered when \(j\neq\ell\).

However, many unwanted same-token terms also return to \(\omega_q\):

\[
QK_j^*K_j,
\]

\[
QV_j^*V_j,
\]

\[
QV_j^*K_j.
\]

Frequency filtering cannot distinguish them.

### No independent physical role labels

Because \(K_j\) and \(V_j\) were produced by linear transformations of the same token field, there may be no independent frequency or polarization label that allows the nonlinear material to select exactly

\[
QK_j^*V_j.
\]

### Local product versus global inner product

A local nonlinear medium generates something like

\[
Q(\mathbf r)
K_j^*(\mathbf r)
V_j(\mathbf r).
\]

Attention requires

\[
\left[
\int
Q(\mathbf r)
K_j^*(\mathbf r)
\,d\mathbf r
\right]
V_j.
\]

The first is a pointwise product.

The second first integrates the query–key overlap to obtain a scalar and then multiplies the complete value vector by that scalar.

They are not generally equivalent.

### Cubic isolation would require carefully designed mixing

One theoretical route would be:

\[
x
\overset{\text{linear}}{\longrightarrow}
(q,k,v)
\overset{\text{linear mixing}}{\longrightarrow}
u_1,\ldots,u_M
\overset{\chi^{(3)}}{\longrightarrow}
|u_m|^2u_m
\overset{\text{linear recombination}}{\longrightarrow}
qk^*v.
\]

The mathematical question would be whether a linear combination of cubic responses

\[
|\alpha q+\beta k+\gamma v|^2
(\alpha q+\beta k+\gamma v)
\]

can cancel all unwanted terms and isolate \(qk^*v\).

Even if this is possible, it is a complicated internal imitation of attention and does not solve the larger architectural problem of stacking many attention layers without repeated conversion.

---

## 4.4 Pre-binding value into the key moves the problem to the input

If the input already contains

\[
v_jk_j,
\]

then interference with the query gives

\[
q^\dagger(v_jk_j)
=
(q^\dagger k_j)v_j.
\]

Mathematically, this solves the multiplication.

Physically, however, creating

\[
(k_j,v_j)
\longrightarrow
v_jk_j
\]

is itself the missing nonlinear key–value binding operation.

This route is only easy when the value is simple:

- a one-hot label,
- a known scalar,
- a predetermined frequency identity,
- a fixed detector index.

It does not solve arbitrary vector-valued attention.

---

## 4.5 Prompt compilation into a configurable mask moves the problem

Attention can be reassociated:

\[
y
=
\sum_j
v_jk_j^\dagger q.
\]

Define

\[
S_{\mathcal P}
=
\sum_j
v_jk_j^\dagger.
\]

Then

\[
y=S_{\mathcal P}q.
\]

Once \(S_{\mathcal P}\) has been constructed, the query mapping is linear and could in principle be implemented by a configurable D²NN.

But something must calculate or physically write

\[
S_{\mathcal P}
=
\sum_j
v_jk_j^\dagger.
\]

If electronics calculates the mask configuration, the core prompt computation is not optical.

If the prompt itself writes the mask through photorefractive, phase-change, carrier, thermal, or resonant memory, the research problem becomes a state-writing problem rather than a simple D²NN problem.

---

# 5. Why one exact optical attention layer may still be a dead end

Even if one attention operation could be implemented, most useful Transformer applications require many layers.

A Transformer repeatedly performs:

\[
X
\rightarrow
\text{attention}
\rightarrow
\text{residual}
\rightarrow
\text{normalization}
\rightarrow
\text{MLP}
\rightarrow
\text{activation}
\rightarrow
\text{next layer}.
\]

If the optical attention result must be detected, the optical field is consumed.

To use the result in another layer, the system needs:

\[
\text{optical}
\rightarrow
\text{electrical}
\rightarrow
\text{optical}.
\]

Across many layers:

\[
O\rightarrow E\rightarrow O\rightarrow E\rightarrow O\cdots
\]

The cost and latency of:

- detectors,
- ADCs,
- memory,
- modulators,
- field generation,
- synchronization,

may dominate the passive propagation advantage.

A useful architecture should ideally have:

\[
\boxed{
\text{one optical input generation}
\rightarrow
\text{many internal operations}
\rightarrow
\text{one final detection}.
}
\]

If it needs one field generation per neural layer, the optical advantage becomes doubtful.

This is why the project should not begin by forcing an exact optical Transformer layer.

---

# 6. The better question: approximate the attention transfer function

Instead of reproducing attention internally, treat the entire trained attention head as a teacher function:

\[
Y_{\mathrm{teacher}}
=
F_{\mathrm{att}}(X).
\]

Ask whether an optical quadratic function can approximate it:

\[
\hat Y
=
F_{\mathrm{quad}}(X)
=
\left\{
\tilde X^\dagger Q_c\tilde X
\right\}_{c=1}^{d_{\mathrm{out}}}.
\]

The optical system does not need identifiable internal \(Q\), \(K\), or \(V\).

It only needs its final input–output behavior to approximate the trained attention head on the relevant data distribution.

This is an **optical attention surrogate**, not an optical imitation of the attention algorithm.

---

# 7. Degrees of freedom versus function order

This distinction is central.

## 7.1 Coefficient degrees of freedom

For a complex input vector

\[
X\in\mathbb C^D,
\]

a general Hermitian quadratic form

\[
X^\dagger QX
\]

has approximately

\[
D^2
\]

real coefficients.

With \(C\) output coordinates, an unconstrained quadratic map contains roughly

\[
CD^2
\]

real coefficients.

More diffractive features and greater depth may improve the processor’s ability to realize different matrices \(Q_c\).

---

## 7.2 Function order

Even with unlimited control over \(Q_c\), the basis functions remain

\[
X_a^*X_b.
\]

Attention contains terms such as

\[
X_a^*X_bX_c.
\]

Therefore, additional phase pixels can increase control over second-order coefficients, but cannot create missing third-order basis functions.

A simple analogy is a polynomial family:

\[
f(x)=a+bx+cx^2.
\]

More accurate control over \(a\), \(b\), and \(c\) does not turn the family into a general cubic family.

Thus:

\[
\boxed{
\text{hardware degrees of freedom control coefficient coverage,}
}
\]

while

\[
\boxed{
\text{nonlinearity order controls which basis functions exist.}
}
\]

---

## 7.3 Two error sources

When approximating attention with optics, separate:

\[
\text{total error}
=
\text{function-class error}
+
\text{hardware-realization error}.
\]

The function-class error is

\[
\mathcal E_{\mathrm{class}}
=
\min_{\{Q_c\}}
\mathbb E
\left[
\left\|
F_{\mathrm{att}}(X)
-
F_{\mathrm{quad}}(X)
\right\|^2
\right].
\]

The hardware error is the extra error caused by the physical D²NN not perfectly realizing the optimal \(Q_c\).

More phase features can reduce hardware error.

They cannot reduce \(\mathcal E_{\mathrm{class}}\) below the best possible quadratic approximation.

This is why the digital approximation experiment must come before the D²NN simulation.

---

# 8. Can a quadratic optical system approximate attention anyway?

## 8.1 Exact equality over a general continuous domain

If the target contains a genuine nonzero cubic component, a quadratic function cannot equal it on a continuous open domain.

Therefore, general unnormalized attention cannot be exactly represented by the strict optical quadratic class.

---

## 8.2 Approximation on a restricted distribution

A trained model does not process every mathematically possible hidden-state vector.

Real hidden states occupy a restricted distribution shaped by:

- the vocabulary,
- token embeddings,
- positional embeddings,
- layer normalization,
- previous network layers,
- the training corpus,
- the model’s learned representation.

On this restricted distribution, a cubic function may correlate strongly with quadratic features.

Therefore, the best quadratic approximation may still be accurate enough for a useful task.

This is an empirical question.

---

## 8.3 Finite datasets

On a finite dataset, a sufficiently large model can memorize input–output associations.

A low training error is therefore not enough.

The surrogate must generalize to:

- unseen sentences,
- unseen token combinations,
- different sequence lengths,
- perturbations,
- possibly another dataset.

Otherwise, it is only memorizing the sampled prompts.

---

## 8.4 One-hot or categorical tokens

Suppose a token is represented as a one-hot vector

\[
x=e_t.
\]

Then

\[
x_ax_b
=
\begin{cases}
x_a,&a=b,\\
0,&a\neq b.
\end{cases}
\]

Higher-order products can collapse to lower-order functions on this discrete domain.

For raw discrete tokens, an attention contribution can be viewed as a lookup table:

\[
F_c(u,t),
\]

where \(u\) is the query-token identity and \(t\) is the context-token identity.

A lookup table can be factorized:

\[
F_c(u,t)
\approx
\sum_{r=1}^{R}
a_{cr}(u)b_{cr}(t).
\]

This is bilinear in suitable token codes and may be optically realizable.

The limitation is that hidden states after the first layer are continuous, not one-hot.

---

## 8.5 Restricted hidden-state manifold

Suppose actual hidden states satisfy approximately

\[
x\otimes x
\approx
Rx
\]

on the model’s data distribution.

Then

\[
q^\dagger M(x\otimes x)
\approx
q^\dagger MRx,
\]

which is bilinear and compatible with pairwise optical interactions.

This need not hold globally.

It might hold approximately:

- for one model,
- at one layer,
- on one task,
- over one range of sequence lengths.

Again, this must be measured rather than assumed.

---

# 9. Natural optical attention-like function class

The most general quadratic contextual output can be expanded token by token:

\[
y_c
=
X^\dagger Q_cX
=
\sum_{i=1}^{T}
\sum_{j=1}^{T}
x_i^\dagger
A_{c,ij}
x_j.
\]

This contains:

- query–context interactions,
- context–context interactions,
- self-energy terms,
- learned weighted correlations,
- position-dependent pairwise couplings.

For a selected query token \(q\), a simpler structured class is

\[
y_c
=
b_c
+
\sum_{j=1}^{T}
q^\dagger A_{c,j}x_j.
\]

This is genuinely contextual:

- changing a context token changes the output;
- changing the query changes how context is interpreted;
- many token interactions can be processed in parallel.

It is not standard attention because it does not multiply a similarity by an independently varying value vector.

A useful name is:

\[
\boxed{
\text{quadratic contextual transformation}
}
\]

or

\[
\boxed{
\text{optical quadratic attention surrogate}.
}
\]

---

# 10. Low-rank separable approximation

Rather than fitting a completely unrestricted \(Q_c\), we can study separation rank.

For one context token, define the complete attention contribution:

\[
F_c(q,x)
=
a(q,x)v_c(x).
\]

Approximate it as

\[
F_c(q,x)
\approx
\sum_{r=1}^{R}
a_{cr}(q)b_{cr}(x).
\]

Then

\[
y_c
=
\sum_jF_c(q,x_j)
\]

becomes

\[
y_c
\approx
\sum_{r=1}^{R}
a_{cr}(q)
\left[
\sum_jb_{cr}(x_j)
\right].
\]

This is attractive because optics naturally supports:

- linear query features,
- linear context features,
- pairwise multiplication by interference,
- physical summation.

The required rank \(R\) becomes a measure of optical complexity:

\[
\boxed{
R
=
\text{number of separable optical feature interactions required.}
}
\]

If approximation error falls quickly with \(R\), the attention function has a compact optical surrogate.

If the singular spectrum decays slowly, the required optical mode count may become impractical.

---

# 11. Relation to the uploaded universal linear-intensity paper

The uploaded reference is:

**M. S. S. Rahman, X. Yang, J. Li, B. Bai, and A. Ozcan, “Universal linear intensity transformations using spatially incoherent diffractive processors,” Light: Science & Applications, 12, 195 (2023). DOI: 10.1038/s41377-023-01234-y.**

Its central setting is different from attention.

Under spatially incoherent illumination, the time-averaged intensity transformation is

\[
\mathbf o=A\mathbf i,
\]

where the physical intensity matrix has nonnegative entries:

\[
A_{mn}=|h_{mn}|^2.
\]

The paper numerically shows that sufficiently deep phase-only diffractive processors can approximate arbitrary matrices in that nonnegative intensity class when the number of trainable phase features is approximately

\[
N\gtrsim 2N_iN_o.
\]

It also reports that shallow one- and two-layer designs fail even when the nominal feature count is large, showing that depth affects reachable operator space.

The paper also demonstrates wavelength-multiplexed transformations.

However:

- the target transformation is fixed or designed in advance;
- the input–output mapping remains linear in intensity;
- it does not dynamically construct an attention operator from a prompt;
- wavelength multiplexing does not imply arbitrary frequency-selective routing of token channels;
- its degree-of-freedom result concerns coefficient coverage, not an increase in functional order.

The lesson for this project is methodological:

1. define the target function class;
2. count or parameterize its degrees of freedom;
3. test approximation error versus physical feature count;
4. test depth;
5. distinguish mathematical representability from physical implementation.

---

# 12. Decisive experiment: use a small trained attention head

The first experiment should be entirely digital.

Do not simulate the D²NN first.

First determine whether the best quadratic function can approximate a real trained attention head.

---

## 12.1 Recommended model

Use the small pretrained BERT model:

```text
google/bert_uncased_L-2_H-128_A-2
```

It contains:

- 2 Transformer layers,
- hidden dimension \(128\),
- 2 attention heads,
- head dimension \(64\).

This is small enough to inspect and train surrogates for, while still containing genuinely trained attention.

---

## 12.2 First target

Select:

- layer index: \(0\),
- head index: \(0\),
- query position: `[CLS]`, index \(0\),
- sequence length: initially \(8\) or \(16\),
- target: the \(64\)-dimensional output of that head before head concatenation and before the attention output projection.

Let

\[
H\in\mathbb R^{L\times128}
\]

be the input to the first attention layer.

The head computes

\[
Q=HW_Q,
\qquad
K=HW_K,
\qquad
V=HW_V,
\]

with

\[
Q,K,V\in\mathbb R^{L\times64}.
\]

For `[CLS]`:

\[
q=Q_{0,:}.
\]

The target output is

\[
y
=
\sum_{j=0}^{L-1}
\alpha_jv_j,
\]

where

\[
\alpha_j
=
\frac{
\exp(q^\top k_j/\sqrt{64})
}{
\sum_{\ell}
\exp(q^\top k_\ell/\sqrt{64})
}.
\]

The teacher mapping is therefore

\[
\boxed{
H\longrightarrow y\in\mathbb R^{64}.
}
\]

---

## 12.3 Why start with one head?

The full BERT layer also contains:

- two heads,
- concatenation,
- output projection,
- residual connection,
- layer normalization,
- feed-forward network,
- GELU,
- another residual connection,
- another normalization.

Using one head isolates the actual attention transfer function:

\[
\operatorname{softmax}
\left(
\frac{QK^\top}{\sqrt{d_h}}
\right)V.
\]

The experimental progression can later be:

\[
\text{one head}
\rightarrow
\text{multihead attention}
\rightarrow
\text{attention sublayer}
\rightarrow
\text{complete Transformer layer}.
\]

---

# 13. Data to collect

Use approximately \(10{,}000\) or more short natural-language sentences.

Possible sources include:

- WikiText,
- AG News,
- SST-2,
- another clean sentence dataset.

The exact dataset is less important than maintaining a proper train/validation/test split by sentence.

For each sample, save:

## 13.1 Layer input

\[
H\in\mathbb R^{L\times128}.
\]

This is the actual physical-input candidate for the surrogate.

For layer \(0\), it is the embedding output entering the first Transformer layer.

## 13.2 Query

\[
q\in\mathbb R^{64}.
\]

## 13.3 Keys

\[
K=
\begin{bmatrix}
k_0\\
k_1\\
\vdots\\
k_{L-1}
\end{bmatrix}
\in\mathbb R^{L\times64}.
\]

## 13.4 Values

\[
V=
\begin{bmatrix}
v_0\\
v_1\\
\vdots\\
v_{L-1}
\end{bmatrix}
\in\mathbb R^{L\times64}.
\]

## 13.5 Attention weights

\[
\alpha\in\mathbb R^L.
\]

## 13.6 Per-token contributions

\[
c_j=\alpha_jv_j.
\]

Then

\[
y=\sum_jc_j.
\]

Saving \(c_j\) allows a separate study of the pairwise contribution function.

## 13.7 Final head output

\[
y\in\mathbb R^{64}.
\]

This is the main teacher target.

---

# 14. Extraction code

```python
import math

import torch
from transformers import AutoModel, AutoTokenizer


MODEL_NAME = "google/bert_uncased_L-2_H-128_A-2"
MAX_LENGTH = 16
LAYER_INDEX = 0
HEAD_INDEX = 0
QUERY_INDEX = 0  # [CLS]


tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Eager attention makes the internal attention path easier to inspect.
model = AutoModel.from_pretrained(
    MODEL_NAME,
    attn_implementation="eager",
)

model.eval()


texts = [
    "The cat sat beside the warm fireplace.",
    "Optical systems can process information using diffraction.",
]


batch = tokenizer(
    texts,
    padding="max_length",
    truncation=True,
    max_length=MAX_LENGTH,
    return_tensors="pt",
)


with torch.no_grad():
    outputs = model(
        **batch,
        output_hidden_states=True,
        output_attentions=True,
        return_dict=True,
    )


# hidden_states[0] is the embedding output entering layer 0.
H = outputs.hidden_states[LAYER_INDEX]

attention_module = model.encoder.layer[LAYER_INDEX].attention.self

# Trained linear projections.
Q = attention_module.query(H)
K = attention_module.key(H)
V = attention_module.value(H)

batch_size, sequence_length, hidden_size = Q.shape
num_heads = model.config.num_attention_heads
head_dim = hidden_size // num_heads


def split_heads(x: torch.Tensor) -> torch.Tensor:
    # Convert [B, L, H] to [B, heads, L, head_dim].
    return x.view(
        batch_size,
        sequence_length,
        num_heads,
        head_dim,
    ).transpose(1, 2)


Q = split_heads(Q)
K = split_heads(K)
V = split_heads(V)

q = Q[:, HEAD_INDEX, QUERY_INDEX, :]  # [B, 64]
keys = K[:, HEAD_INDEX, :, :]         # [B, L, 64]
values = V[:, HEAD_INDEX, :, :]       # [B, L, 64]

scores = torch.einsum("bd,bld->bl", q, keys)
scores = scores / math.sqrt(head_dim)

valid_tokens = batch["attention_mask"].bool()

scores = scores.masked_fill(
    ~valid_tokens,
    torch.finfo(scores.dtype).min,
)

attention_weights = torch.softmax(scores, dim=-1)

contributions = (
    attention_weights.unsqueeze(-1)
    * values
)  # [B, L, 64]

target_output = contributions.sum(dim=1)  # [B, 64]

print("Layer input:", H.shape)
print("Query:", q.shape)
print("Keys:", keys.shape)
print("Values:", values.shape)
print("Attention weights:", attention_weights.shape)
print("Contributions:", contributions.shape)
print("Target head output:", target_output.shape)
```

A validation step should compare `target_output` with the corresponding internal head output reconstructed from the model implementation to ensure that the extraction is correct.

---

# 15. Experimental hierarchy

The experiment should not jump directly to one complicated surrogate.

Use a hierarchy.

## 15.1 Baseline 0: mean predictor

Predict the mean training output:

\[
\hat y=\mathbb E[y].
\]

This establishes the minimum useful baseline.

## 15.2 Baseline 1: linear surrogate

Flatten the layer input:

\[
X=\operatorname{vec}(H).
\]

Fit

\[
\hat y=AX+b.
\]

This tests how much of the attention output is already linearly predictable.

## 15.3 Model 2: general quadratic surrogate

Fit

\[
\hat y_c
=
\tilde X^\top Q_c\tilde X.
\]

For real BERT states, the first experiment can use real quadratic forms.

This is the mathematical upper bound for a real-valued linear optical system followed by square-law detection, assuming completely free \(Q_c\).

However, the parameter count is large.

For \(L=16\) and hidden dimension \(128\),

\[
D=16\times128=2048.
\]

A full symmetric quadratic matrix contains roughly

\[
\frac{D(D+1)}{2}
\approx
2.1\times10^6
\]

parameters per output coordinate.

For 64 outputs, this is too large for an initial experiment.

Therefore, practical low-rank forms are required.

---

# 16. Practical low-rank quadratic surrogate

A scalable quadratic surrogate is

\[
a=UX,
\qquad
b=VX,
\]

\[
g=a\odot b,
\]

\[
\hat y=Wg+c.
\]

Here:

- \(U\in\mathbb R^{R\times D}\),
- \(V\in\mathbb R^{R\times D}\),
- \(g\in\mathbb R^R\),
- \(W\in\mathbb R^{64\times R}\).

For output coordinate \(c\),

\[
\hat y_c
=
c_c
+
\sum_{r=1}^{R}
W_{cr}
(u_r^\top X)
(v_r^\top X).
\]

This is quadratic in \(X\).

The rank \(R\) controls the number of pairwise feature products.

This structure is physically meaningful:

1. the D²NN creates linear projections \(u_r^\top X\);
2. another set of projections creates \(v_r^\top X\);
3. interference or square-law detection creates their products;
4. optical or detector-domain summation combines them.

The digital experiment should test

\[
R=
1,2,4,8,16,32,64,128,256,\ldots
\]

and plot approximation error versus \(R\).

---

## 16.1 Symmetric quadratic form

If the detector only generates squared magnitudes of one projection, use

\[
\hat y_c
=
c_c
+
\sum_{r=1}^{R}
\lambda_{cr}
(u_r^\top X)^2.
\]

For complex fields:

\[
\hat y_c
=
c_c
+
\sum_{r=1}^{R}
\lambda_{cr}
|u_r^\dagger X|^2.
\]

A general Hermitian quadratic form can be decomposed as

\[
Q_c
=
U_c\Lambda_cU_c^\dagger,
\]

so

\[
X^\dagger Q_cX
=
\sum_r
\lambda_{cr}
|u_{cr}^\dagger X|^2.
\]

Negative coefficients require:

- differential detection,
- balanced optical outputs,
- subtraction,
- or coherent signed beat phasors.

Under a strict no-electronic-computation rule, sign handling must be considered part of the optical architecture rather than silently assumed.

---

# 17. Structured query–context quadratic surrogate

The fully flattened quadratic model includes every interaction between every pair of positions.

A more attention-like but still optical model uses only query–context terms:

\[
\hat y
=
b
+
\sum_{j=1}^{L}
W
\left[
(Uh_q)\odot(Vh_j)
\right].
\]

Here:

- \(h_q\) is the hidden state at `[CLS]`,
- \(h_j\) is a context hidden state,
- \(U,V\in\mathbb R^{R\times128}\),
- \(W\in\mathbb R^{64\times R}\).

Expanded:

\[
\hat y_c
=
b_c
+
\sum_j
\sum_{r=1}^{R}
W_{cr}
(u_r^\top h_q)
(v_r^\top h_j).
\]

This is a low-rank pairwise contextual map.

It directly matches the optical idea:

- one frequency labels each token,
- beat channels expose query–context interactions,
- the network learns the similarity basis,
- the outputs sum over context tokens.

It does not multiply a similarity by a separate value vector. Instead, the complete trained output coordinate is approximated directly by pairwise query–context features.

---

## 17.1 Add context–context terms

If query–context terms are insufficient, expand to

\[
\hat y
=
b
+
\sum_j
W_q
\left[
(U_qh_q)\odot(V_qh_j)
\right]
+
\sum_{i,j}
W_c
\left[
(U_ch_i)\odot(V_ch_j)
\right].
\]

This approaches the general quadratic contextual function:

\[
\hat y_c
=
\sum_{i,j}
h_i^\top A_{c,ij}h_j.
\]

If context–context terms greatly improve performance, it means the optical surrogate needs global pairwise context processing rather than only query retrieval.

---

# 18. Pairwise contribution experiment

Rather than fitting the entire head output immediately, study each token contribution:

\[
c_j=\alpha_jv_j.
\]

The target pairwise mapping is

\[
(q,h_j,\text{rest of context})
\longrightarrow
c_j.
\]

Because softmax normalization depends on every key, \(c_j\) is not strictly a function of only \((q,h_j)\).

Therefore, run two variants.

## 18.1 Unnormalized contribution

Define

\[
\tilde c_j
=
e^{q^\top k_j/\sqrt{d_h}}v_j
\]

or, for linear attention,

\[
\tilde c_j
=
(q^\top k_j)v_j.
\]

Study whether

\[
\tilde c_j
\]

has a low-rank separable approximation.

## 18.2 Full normalized contribution

Fit

\[
c_j=\alpha_jv_j
\]

using:

- pairwise features of \(q\) and \(h_j\),
- plus global context summary features.

The performance gap between unnormalized and normalized targets measures how much difficulty is caused by softmax competition across tokens.

---

# 19. Alternative diagnostic using \(Q\), \(K\), and \(V\)

It is useful to run a diagnostic surrogate using already extracted \(q,k_j,v_j\):

\[
(q,K,V)\longrightarrow y.
\]

This is not the final physical test because the optical input is the original token or hidden-state field, not precomputed \(Q,K,V\).

Nevertheless, it answers a narrower question:

> Is the difficulty mainly in generating \(Q,K,V\), or is the score–value structure itself impossible to approximate quadratically?

Results must be clearly separated:

- **Diagnostic input:** \(q,K,V\), not physically admissible under the strict assumptions.
- **Physical input:** \(H\), or the actual token field.

A good diagnostic result does not prove physical feasibility.

---

# 20. Dataset splitting and generalization

Use a split such as:

- 70% training,
- 15% validation,
- 15% test.

Split by complete sentence before tokenization.

Do not allow near-duplicate sentences across splits.

Also test:

- sequence lengths not seen during training,
- different text domains,
- token replacement,
- word-order perturbation,
- rare tokens,
- padding patterns.

This distinguishes real function approximation from memorization.

---

# 21. Metrics

Use several metrics because mean-square error alone may hide important behavior.

## 21.1 Normalized mean-square error

\[
\mathrm{NMSE}
=
\frac{
\mathbb E\|y-\hat y\|_2^2
}{
\mathbb E\|y\|_2^2
}.
\]

## 21.2 Variance-normalized error

\[
\mathrm{VNME}
=
\frac{
\mathbb E\|y-\hat y\|_2^2
}{
\mathbb E\|y-\mathbb E[y]\|_2^2
}.
\]

This compares against the mean predictor.

## 21.3 \(R^2\)

Compute overall and per output coordinate.

## 21.4 Cosine similarity

\[
\cos(y,\hat y)
=
\frac{
y^\top\hat y
}{
\|y\|_2\|\hat y\|_2
}.
\]

This is useful if the direction of the hidden vector matters more than its absolute scale.

## 21.5 Relative norm error

\[
\frac{
\|y-\hat y\|_2
}{
\|y\|_2+\epsilon
}.
\]

## 21.6 Downstream agreement

If the tiny BERT model is fine-tuned for classification, replace its attention output with the surrogate and measure:

- classification accuracy,
- logit agreement,
- top-1 agreement,
- calibration shift.

A surrogate may have noticeable hidden-state error but preserve the final decision.

---

# 22. Important controls

## 22.1 Linear baseline

If the quadratic model does not significantly outperform a linear model, then the contextual interaction may not be meaningfully captured.

## 22.2 Small nonlinear MLP baseline

Fit a small MLP with a similar parameter count.

This is not optically admissible, but shows whether the teacher mapping is learnable from the data at all.

## 22.3 Shuffled-context control

Randomly shuffle context tokens across sentences.

A genuinely contextual surrogate should deteriorate.

## 22.4 Query-only control

Predict from \(h_q\) alone.

If query-only prediction is already strong, then apparent attention approximation may be exploiting redundancy rather than modeling context.

## 22.5 Context-only control

Remove the query.

This tests whether the target is dominated by a global sentence summary.

## 22.6 Position-only control

Use token positions without token content.

This detects trivial positional behavior in the selected attention head.

---

# 23. Experimental progression

A sensible sequence is:

## Stage 1: first layer, one head, `[CLS]`

This is the simplest real trained target.

## Stage 2: different heads in layer 0

Some heads may be much easier to approximate than others.

## Stage 3: second layer

Later-layer states are more continuous and contextual, so the quadratic approximation may become harder.

## Stage 4: all heads together

Approximate the concatenated multihead output.

## Stage 5: post-attention output projection

Include the learned linear head-combination matrix.

Because the output projection is linear, it does not change the polynomial order and may even make the total output easier to approximate.

## Stage 6: attention sublayer with residual

Add the input residual:

\[
H+\operatorname{MHA}(H).
\]

The residual contains a linear component that the augmented quadratic model can represent.

## Stage 7: final task logits

Fine-tune the tiny model on a simple task and approximate only the final decision.

This may be the most practical optical-accelerator target.

---

# 24. Decision logic

The experiment should produce a decisive interpretation.

## Case A: best quadratic surrogate performs poorly

If even a flexible high-rank quadratic model has large test error, then:

\[
\boxed{
\text{the strict D²NN-plus-detector architecture cannot approximate that attention mapping well.}
}
\]

No phase-mask optimization can rescue it because the digital quadratic model is already an upper bound on the function class.

## Case B: quadratic works, but only at very high rank

Then attention is approximately quadratic on the data distribution, but the required optical mode count or detector count may be impractical.

The paper question becomes a scaling study:

\[
\text{error versus quadratic rank versus optical DoF}.
\]

## Case C: low-rank quadratic works well

This is the most interesting outcome.

It suggests that the trained attention head has a compact pairwise contextual surrogate:

\[
F_{\mathrm{att}}(X)
\approx
F_{\mathrm{quad}}(X).
\]

Then a D²NN could potentially approximate the transfer function without implementing attention internally.

## Case D: works only for final logits or final decisions

Then the optical processor is not an attention-layer replacement.

It may still be useful as a terminal contextual readout or classification accelerator.

## Case E: works for early layer but not later layer

Then the architecture may be suitable for:

- front-end contextual processing,
- discrete or near-discrete token representations,
- early-layer acceleration,

but not for replacing deep attention blocks.

## Case F: training error is low but test error is high

Then the quadratic surrogate is memorizing the finite dataset and does not represent a general attention-like mechanism.

---

# 25. Mapping a successful surrogate to optics

Only after the digital test succeeds should the D²NN be simulated.

The workflow is:

\[
\text{trained attention teacher}
\rightarrow
\text{best quadratic surrogate}
\rightarrow
\text{hardware-constrained quadratic surrogate}
\rightarrow
\text{physical D²NN}.
\]

## 25.1 Mathematical quadratic model

Fit

\[
\hat y_c
=
\tilde X^\dagger Q_c\tilde X.
\]

## 25.2 Low-rank decomposition

Decompose

\[
Q_c
\approx
\sum_{r=1}^{R}
\lambda_{cr}
u_{cr}u_{cr}^\dagger
\]

or

\[
Q_c
\approx
\sum_{r=1}^{R}
a_{cr}b_{cr}^\dagger.
\]

## 25.3 Optical linear projections

Train the D²NN to generate the required linear projections:

\[
u_{cr}^\dagger X,
\qquad
a_{cr}^\dagger X,
\qquad
b_{cr}^\dagger X.
\]

## 25.4 Pairwise detection

Use detector intensity or beat phasors to form the quadratic products.

## 25.5 Optical summation

Determine whether the required terms can:

- add coherently at one beat frequency,
- add as intensities at one detector,
- use balanced outputs for signs,
- remain separate output channels.

No electronic weighted summation should be silently included if the goal is an all-optical computation.

---

# 26. Physical limitations to test after the mathematical experiment

A successful digital quadratic approximation is necessary but not sufficient.

The physical simulation should test:

- phase-only versus complex modulation,
- number of diffractive layers,
- number of trainable features,
- detector count,
- beat-frequency spacing,
- coherence time,
- phase noise,
- frequency drift,
- detector bandwidth,
- dynamic range,
- quantized phase,
- fabrication error,
- layer misalignment,
- unwanted context–context beats,
- sign and complex-phase recovery,
- optical loss,
- rank limitations of detector forms.

---

# 27. Candidate paper framing

The paper should not initially claim:

> We implement a Transformer optically.

It should ask:

> Can a linear diffractive processor followed by square-law detection approximate the transfer function of a trained attention head without reproducing the internal attention algorithm?

A possible framing is:

## Working title

**Quadratic Optical Surrogates for Trained Attention Functions**

## Central mathematical observation

\[
\text{linear optical propagation}
+
\text{square-law detection}
\Rightarrow
\text{quadratic contextual functions}.
\]

## Central limitation

General unnormalized attention is cubic in raw hidden states, and softmax attention contains still higher-order interactions.

## Central hypothesis

On the restricted hidden-state distribution of a trained model, the attention transfer function may admit an accurate low-rank quadratic approximation.

## Central experiment

Fit the best quadratic surrogate to a small trained attention head before imposing any optical constraints.

## Central physical question

If the quadratic approximation is accurate, can a phase-only D²NN realize the required quadratic forms with practical depth and degrees of freedom?

---

# 28. Current bottom line

Under the strict system assumptions:

\[
\boxed{
\text{the optical field remains linear in the token input until final detection.}
}
\]

The detector gives:

\[
\boxed{
X^\dagger QX,
}
\]

or possibly

\[
\boxed{
|X^\dagger QX|^2
}
\]

if beat power is used.

General attention requires higher-order interactions:

\[
\boxed{
(q^\dagger k_j)v_j,
}
\]

which is cubic in the raw hidden states before softmax.

Therefore, exact general attention is not in the strict quadratic optical function class.

However, the decisive question is not exact symbolic equality. It is:

\[
\boxed{
\min_Q
\mathbb E
\left[
\left\|
F_{\mathrm{att}}(X)
-
F_{\mathrm{quad}}(X)
\right\|^2
\right].
}
\]

If this minimum is small on real unseen hidden states from a trained model, then the optical system may implement a useful attention-like transfer function without imitating attention internally.

If it is large, the idea is a dead end under the current physical assumptions.

That digital approximation experiment is the correct next step.
