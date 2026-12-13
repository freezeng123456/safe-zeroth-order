# Two batches on the plateau family

Let \(F=f/2.5\). For even \(d\), any randomized two-batch algorithm using
\(k=d/2\) paid exact values in the unit ball, plus \(F(0)=0\), has worst
expected **normalized** gap at least
\[
 R-\tfrac12 b^2 C,\qquad R=.36^2-.33^2/7,\quad b=.006.
\]

| Even \(d\) at least | 3,000 | 5,000 | 10,000 | 20,000 |
|---|---:|---:|---:|---:|
| Valid \(C\) | .263 | .232 | .219 | .215 |

The proof averages over a uniform orthonormal pair \((e,r)\) and an independent
fair branch \(i\), all fixed before the algorithm's private coins. Fix those
coins throughout. The lower bound also holds with bounded adverse errors,
since identically zero errors are allowed.

## Family and scalar benchmark

Write \(t=e^\top x,\ z=r^\top x\) and
\[
 F(x)=\tfrac12\|x\|^2-\psi_i(t)-b H_i(t)\chi(z).
\]
Use \(T=.30,.36\) by branch, \(a=2T,\ w=.03\). From \(\psi(0)=0\),
\(\psi'\) equals .642 through .14, interpolates linearly to \(a\) at
\(T-3w\) (.21 or .27), is constant through \(T+w\), then has slope
\(\rho_1=2(R-.09)/(.27^2+2(R-.09))\) or \(\rho_2=-.4\).
For \(v=|t-T|/w\), \(H=1-2v^2\) through \(1/2\), then
\(2(1-v)_+^2\). The odd \(\chi\) has derivative 1 through \(|z|=.009\),
decreasing linearly to 0 at .033 and zero thereafter.

For completeness, the Hessian of \(F\) lies between \(.4I\) and \(1.6I\)
almost everywhere. Outside the bump this follows from \(|\psi''|\le .6\).
Inside, \(\psi''=0\). With \(q=\chi'\), the absolute diagonal entries of
the perturbation are at most \(.56-.32q^2,\ .25H\), and its squared
off-diagonal entry is at most \(.32q^2\min(H,1-H)\). The determinant test
against \(.6I\) holds since
\[
 (.04+.32q^2)(.60-.25H)-.32q^2\min(H,1-H)\ge .011
\]
by checking \(H=0,1/2,1\). The gradients are Lipschitz. The minimizer is
\(x_*=[T+w+(T-w)/(1-\rho_i)]e\), outside the bump and inside the ball.

For a \(k\)-plane \(V\), let \(u=P_Ve,\ p=\|u\|^2,\ \Delta=p-1/2\).
The exact minimizer in \(V\) with \(b=0\) is \(x_0=\alpha u\), where
\(\alpha=\psi'(\alpha p)\). It lies in the ball. Write
\[
 L(p)=\max_t\{\psi(t)-t^2/(2p)\},\qquad
 \ell(p)=\psi(T)-aT+a^2p/2 .
\]
The null case \(p=0\) uses continuity. The scalar gap is \(L(1)-L(p)\).
Direct integration gives \(L(1)-\ell(1/2)=T^2+\rho_i(T-w)^2/[2(1-\rho_i)]=R\).
The only positive deviation of \(\psi\) above its plateau tangent is bounded
by \(\rho_1(t-T-w)_+^2/2\) on branch 1 and
\(.6(T-3w-t)_+^2/2\le .6(T-w-t)_+^2/2\) on branch 2.
Completing the scalar square therefore gives
\[
 L(p)-\ell(p)\le
 \frac{m a^2}{2(1-mp)}(\pm\Delta-w/a)_+^2
 \le \tfrac14(\pm\Delta-1/24)_+^2 ,
\]
using \((m,\pm)=(\rho_1,+),(.6,-)\) respectively. In the second branch
the positive part is nonzero only for \(p<1/2\).

## What two batches can learn

Pad the first \(n\) queries to an \(n\)-plane \(W\). Simulate first responses
using the common linear piece of \(\psi\) everywhere. They are correct on
the event \(G\) that all first sites satisfy \(|t|\le .14\).
The spherical coordinate bound gives \(\Pr(G^c)\le d e^{-49d/5000}\)
by a union bound. Indeed the even moments of a unit spherical coordinate
are \((2j-1)!!/[d(d+2)\cdots(d+2j-2)]\), bounded by Gaussian moments of
variance \(1/d\).

Pad \(W\) and the simulated second sites to a common \(k\)-plane \(V\).
This plane depends only on \(P_W e\), so \(p\sim{\rm Beta}(d/4,d/4)\)
by conditional rotational symmetry in \(W^\perp\). In particular
\(\mathbb E\ell(p)=\ell(1/2)\). For \(x>0\) the one-sided tails of
\(\Delta\) are at most \(e^{-dx^2}\). For \(x<1/2\), write \(p=X/(X+Y)\)
for independent chi-squares of \(d/2\) degrees of freedom. The exponential
moment bound on \((1-2x)X-(1+2x)Y\) at \(x/(1-4x^2)\) gives
\((1-4x^2)^{d/4}\). Thus
\[
 \mathbb E(\pm\Delta-h)_+^2\le
 2\int_0^\infty v e^{-dh^2-2dhv}\,dv=\frac{e^{-dh^2}}{2d^2h^2}.
\]
The expected scalar gap restricted to \(G\) is at least
\(R-72e^{-d/576}/d^2-d e^{-49d/5000}\), since this gap belongs to \([0,1]\).

Grant \(u,i\) and \(P_S r\), where \(S=S_i\) spans the second sites with
\(H_i(t)>0\), and \(s_i=\dim S_i\). These data give all observations on \(G\).
The two open intervals where \(H_i>0\) are disjoint. A site contributing to either requires
\(|t|\ge .27\). Each site lies in \(W\) plus one direction chosen from
the first responses. The expected squared projection of \(e\) onto this
padded \((n+1)\)-plane is \((n+1)/d\). Markov's inequality gives
\[
 \mathbb E(s_1+s_2)\le (k-n)\min\{1,(n+1)/(.27^2d)\}
 \le k-.27^2d+1.
\]
The first expression increases up to \(n=.27^2d-1\) and then decreases.
For \(n=k\) the rank is zero. This charges for the first queries needed
to find either support.

## Cost of using the second axis

The grant also determines \(V\), since \(P_Wu=P_We\). Conditional on
\(P_We\), the plane is fixed and the prior is invariant under reflection
through \(V\). Reflection preserves \(G\) and the grant, so projecting the
output onto \(V\) cannot increase conditional expected loss on \(G\) by
convexity. Now condition further on the entire \(e\) for the
analysis. With \(Q=I-ee^\top,\ s=\dim S\), observing \(P_Sr\) is equivalent
to observing \(m=P_{QS}r\) for fixed \(e\). The remaining vector is uniform
on a sphere in dimension \(d-1-s\) almost surely. All expectations denoted
by a bar below are conditional on \(e,i,m\).

Set \(n_0=u/\sqrt p,\ t_0=\alpha p\),
\[
 A=\overline{\chi(r^\top x_0)},\quad
 C_0^2=\overline{(r^\top n_0)^2},\qquad
 D^2=\|m\|^2+1/(d-1-s).
\]
For \(x=x_0+h n_0+y\in V,\ y\perp n_0\), Lipschitzness gives
\[
 |A|\le\alpha\sqrt p\, C_0,\qquad
 |\overline{\chi(r^\top x)}-A|\le C_0|h|+D\|y\|
\]
using the conditional second moment of \(r\).
Freeze \(\chi\) at \(A\). The resulting axial curvature is at least
\(1-.6p\), because \(\psi''=0\) on the bump and
\(b\|H''\|_\infty\|\chi\|_\infty=.56\). The scalar derivative at
\(x_0\) vanishes before this perturbation. Completing squares in \(h,y\)
therefore yields
\[
 \overline{F(x)}\ge -L(p)-b A H(t_0)
 -\tfrac12 b^2\left[D^2+
 \frac{C_0^2(1+\alpha p |H'(t_0)|)^2}{1-.6p}\right].
\]
Average over \(m\) given \(e,i\). Oddness cancels \(A\) exactly,
\(\mathbb E\|m\|^2=s/(d-1)\) and \(\mathbb E C_0^2=(1-p)/(d-1)\).
The event \(G\) depends only on \(e\), so we may drop its indicator from
the nonnegative costs. Whenever \(H'(t_0)\ne0\), \(\alpha=a\), whence
\(\alpha p|H'(t_0)|\le Bp|\Delta|\) with \(B=4a^2/w^2\).

For \(g(p)=(1-p)/(1-.6p)\), pair \(p\) with \(1-p\). The function
\(g\) is decreasing and concave, whereas \((1+Bp|\Delta|)^2\) increases
across each pair. Thus the expectation of their product is at most
\(g(1/2)=5/7\) times the expectation of the square. Write
\(v=\mathbb E\Delta^2=1/[2(d+2)]\),
\(j=\mathbb E\Delta^4=3/[4(d+2)(d+6)]\).
Symmetry and \(\mathbb E|\Delta|\le\sqrt v\) give the valid coefficient
\[
 \frac{k-.27^2 d+1}{2(d-1)}+\frac{1}{d-k-1}
 +\sum_{B\in\{1600,2304\}}\frac{5[1+B\sqrt v+B^2(v/4+j)]}{14(d-1)}
 +\frac{2}{b^2}\left[\frac{72e^{-d/576}}{d^2}+d e^{-49d/5000}\right].
\]
All terms decrease for \(d\ge3000\). Run `python3 lower.py` for rational
upper bounds at the four endpoints. The script rounds the square root up
and uses \(e^{-x}\le (1+x/1024)^{-1024}\).
