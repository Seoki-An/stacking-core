# 6D contact limit surface

`limit_surface_6d` extends the 4D sliding–torsion model with two tipping
moments. The new moments represent a shift of the center of pressure within
an estimated elliptical contact patch, allowing the contact to resist rocking.

## Coordinates and admissible impulses

The contact impulse is ordered as

$$
\lambda=(\lambda_{t_1},\lambda_{t_2},N,\lambda_\tau,m_a,m_b)^{\mathsf T}.
$$

The first two components act along the contact tangents, and $N$ acts along
the contact normal $\mathbf n$. The last three are angular impulses about
$\mathbf n$, the first patch axis $\mathbf e_a$, and the second patch axis
$\mathbf e_b$, respectively. The patch axes satisfy
$\mathbf e_b=\mathbf n\times\mathbf e_a$ and can be rotated relative to the
contact tangents. Their semi-axis lengths are $a$ and $b$.

For positive coefficients and semi-axes, admissibility means

$$
N\ge0,\qquad
\frac{\lambda_{t_1}^2+\lambda_{t_2}^2}{\mu^2}
+\frac{\lambda_\tau^2}{\mu_\tau^2}\le N^2,
\qquad
\frac{m_a^2}{b^2}+\frac{m_b^2}{a^2}\le N^2.
$$

Sliding and torsion share one friction budget. Tipping has a separate budget
that depends on the patch dimensions and normal impulse, rather than on
$\mu$. These two constraints share $N$; they do not form one combined
five-dimensional ellipsoid at fixed $N$.

The existing torsional coefficient for a uniform-pressure ellipse is

$$
\mu_\tau=\mu\frac{4A}{3\pi}
E\!\left(\sqrt{1-B^2/A^2}\right),
\qquad A=\max(a,b),\quad B=\min(a,b),
$$

where $E$ is the complete elliptic integral of the second kind. For a circle
of radius $R$, $\mu_\tau=2\mu R/3$; zero friction or zero patch size gives
zero analytically. The CPU simulator floors $\mu_\tau$ at machine epsilon
when $\mu>0$.

## Why the tipping constraint uses crossed semi-axes

A moment about $\mathbf e_a$ moves the center of pressure along
$\mathbf e_b$, and a moment about $\mathbf e_b$ moves it along
$\mathbf e_a$. For $N>0$, the magnitudes of its coordinates are

$$
|c_a|=\frac{|m_b|}{N},\qquad |c_b|=\frac{|m_a|}{N}.
$$

Their signs depend on the wrench convention, but patch containment is always

$$
\frac{c_a^2}{a^2}+\frac{c_b^2}{b^2}\le1
\quad\Longleftrightarrow\quad
\frac{m_a^2}{(Nb)^2}+\frac{m_b^2}{(Na)^2}\le1.
$$

Thus the spatial patch induces a moment ellipse with semi-axes
$L_a=Nb$ and $L_b=Na$. For example, with $N=2$, $a=2$, and $b=0.5$,
the moment limits are $L_a=1$ and $L_b=4$. Both individual maxima cannot
be reached simultaneously: the sum of their squared normalized moments
must remain at most one.

## Projection onto the moment ellipse

Given a trial impulse, a non-positive trial normal impulse returns the
zero six-vector. Otherwise, the normal impulse stays fixed. Components
1–4 use the existing 4D friction projector, and components 5–6 use the
moment projection below.

For trial moments $\widehat{\mathbf m}=(\widehat m_a,\widehat m_b)$,
the moment projection solves

$$
\min_{\mathbf m}\ \frac12\|\mathbf m-\widehat{\mathbf m}\|_2^2
\quad\text{subject to}\quad
\sum_{i\in\{a,b\}}\frac{m_i^2}{L_i^2}\le1.
$$

An interior or boundary point is returned unchanged. For an exterior point,
introduce the non-negative multiplier $\kappa$ in the Lagrangian

$$
\mathcal L=\frac12\|\mathbf m-\widehat{\mathbf m}\|_2^2
+\frac\kappa2\left(\sum_i\frac{m_i^2}{L_i^2}-1\right).
$$

Stationarity gives

$$
m_i-\widehat m_i+\kappa\frac{m_i}{L_i^2}=0
\quad\Longrightarrow\quad
\boxed{m_i=\frac{L_i^2\widehat m_i}{L_i^2+\kappa}}.
$$

The active boundary condition determines a unique $\kappa>0$:

$$
F(\kappa)=\sum_i\frac{L_i^2\widehat m_i^2}
{(L_i^2+\kappa)^2}=1.
$$

This is Euclidean projection in moment coordinates. Generally it is not
radial scaling: each coordinate shrinks by a different factor. The residual
$\widehat{\mathbf m}-\mathbf m$ is parallel to the ellipse's outward normal
$(m_a/L_a^2,m_b/L_b^2)$. For a circle, both shrink factors coincide and the
projection is radial. At fixed $N$, the conversion to center-of-pressure
coordinates only swaps axes, changes signs, and applies the common scale
$1/N$, so this also gives Euclidean projection onto the spatial patch.

## Scalar root iteration

The current implementation solves $h(\kappa)=1$, where

$$
q_i=L_i^2,\qquad w_i=q_i\widehat m_i^2,\qquad
h(\kappa)=F(\kappa)^{-1/2}.
$$

This transformation is exactly linear for a circular moment ellipse. Its
derivative and Newton step are

$$
h'(\kappa)=h(\kappa)^3\sum_i\frac{w_i}{(q_i+\kappa)^3},
\qquad
\kappa_{\mathrm{Newton}}=\kappa-\frac{h(\kappa)-1}{h'(\kappa)}.
$$

The initial bracket is

$$
\ell=\max\left(0,\max_i(L_i|\widehat m_i|-q_i)\right),\qquad
u=\max\left(\ell,\sqrt{\sum_i w_i}-\min_i q_i\right).
$$

Iteration starts at $\kappa=\ell$. If $h<1$, the lower bound moves to
$\kappa$; otherwise the upper bound moves to it. A finite Newton candidate
strictly inside the updated bracket is accepted; otherwise the next iterate
is the bracket midpoint. The stopping criterion is

$$
|\kappa_{\mathrm{next}}-\kappa|
\le\mathrm{tol}\,(\kappa+\min_i q_i),
$$

subject to `max_iters`. Defaults are `tol = 1e-5` and `max_iters = 20`.
The result is a numerical approximation to the Euclidean projection.

If either $L_i$ is zero, the feasible set is a segment or point. The code
sets the corresponding moment to zero and clamps the remaining coordinate
to its interval. This avoids division by zero.

## Integration and scope

The contact Jacobian's angular rows are ordered normal, first patch axis,
second patch axis: local $z,x,y$. With the current signs, they measure
the projections of $\boldsymbol\omega_1^f-\boldsymbol\omega_2^f$; the
translational rows measure point velocity 2 minus point velocity 1. The
solver factor multiplies all rows by the timestep.

The overall projector keeps a positive trial $N$ fixed and projects the
friction and tipping blocks independently. It does not minimize distance
over all six coordinates while allowing $N$ to change. The inherited 4D
projector retains its small-coefficient approximations. The two admissibility
constraints approximate the patch wrench capacity; they do not explicitly
solve for a shared distributed pressure and friction field.

Both CPU and CUDA paths currently implement the 6D model and the same
moment root iteration. The CUDA moment routine uses `float` arithmetic.

Relevant implementations:

- [CPU 6D projection](../src/core/contact/limit_surface_6d.cpp)
- [Existing 4D friction projection](../src/core/contact/limit_surface_4d.cpp)
- [Patch estimation and CPU contact Jacobian](../src/simulation/simulator.cpp)
- [CUDA contact projections](../src/simulation/cuda/contact.cuh)
- [Projection configuration](../include/stacking_core/contact/limit_surface_4d.hpp)
