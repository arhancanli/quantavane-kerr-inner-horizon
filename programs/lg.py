"""Rigorous bounds for the flux on the negative axis (Section 7 of the paper).

Equation: (z d/dz)^2 X + s^2 q X = 0, q = tau z + b^2, b = z^2 + delta; X is recessive at infinity in 0 < arg z < pi/2.
Two uses:  z-plane:   rho = beta z, beta^3 = 2k/W, k = 2n+1, s = sigma = (2k)^(2/3) W^(1/3), delta = W/sigma, tau = 1;
           rho-plane: z = rho, s = W, delta = 1, tau = 2k/W.
In both cases X ~ rho^-1 e^{i W (ln rho + rho^2/2)}, up to a constant of modulus 1 that cancels in the flux.
Lemma used: w = const (s^2 q)^{1/4} X, d xi = s sqrt(q) d zeta, zeta = ln z, w_xixi = -(1+psi) w, |psi xi'| = |5 q1^2 - 4 q q2|/(16 |s| |q|^{5/2}),
q1 = zq', q2 = z q1'.  P = (w - i w_xi)/2, M = (w + i w_xi)/2:  P' = i xi' P + i xi' psi w/2,  M' = -i xi' M - i xi' psi w/2.
On the ray from infinity (Im xi monotone, this is checked) w = e^{i xi}(1+h), |h| <= e^v - 1, |h_xi| <= v e^v, v = V/|s|.
At a point -z0 of the negative axis |X| |z X'| <= |W| (|P|+|M|)^2 (1 + G/|s|), G = |q1|/(4 |q|^{3/2}).
All enclosures are Arb balls; the numbers taken from them are upper (lower) ends, and sums of them in double precision carry a factor 1.00001."""
import math
import numpy as np
from flint import acb, arb, ctx
I = acb(0, 1)
up = lambda x: float(x.upper())
lo = lambda x: float(x.lower())
def box(x0, x1, y0=0., y1=0.):
    """ball that contains the rectangle [x0,x1] + i [y0,y1]"""
    return acb(arb((x0+x1)/2, (x1-x0)/2*1.0000001+1e-15), arb((y0+y1)/2, (y1-y0)/2*1.0000001))
def num(tau, dl, z, b):
    """(5 q1^2 - 4 q q2)/16"""
    z2 = z*z; return (tau*tau*z2+tau*z*(40*z2*b-64*z2*z2-32*dl*z2-4*b*b)+16*z2*b*b*(z2-2*dl))/16
def ray(tau, dl, th, Ra, chs, n1):
    """z = e^{i th}/t, 0 <= t <= 1/Ra: V, the integral T, or None. xi/s = z^2/2 + delta ln z - T at z = Ra e^{i th}"""
    e = (I*arb(th)).exp(); em = e**-1; em2 = em*em; em3 = em2*em; t1 = 1/Ra; V = 0.; T = acb(0); dt = arb(t1)/n1
    for i in range(n1):
        t = arb((i+.5)/n1*t1, .5/n1*t1*1.0000001); t2 = t*t; b = 1+dl*t2*em2; c3 = tau*t2*t*em3; q = b*b+c3
        if not (q.real > 0): return None
        r = q.sqrt(); nm = (c3*c3+c3*(40*b-64-32*dl*t2*em2-4*b*b)+16*b*b*(1-2*dl*t2*em2))/16
        V += up(abs(nm/(q*q*r))*t*dt); T += tau*em/(r+b)*dt
        if any(lo((c*r*e*e).imag) < 0 for c in chs): return None
    za = arb(Ra).log()+I*arb(th); z = za.exp()
    prev = (z*z*((1+dl*em2/arb(Ra)**2)**2+tau*em3/arb(Ra)**3).sqrt()).mid()
    return V, z*z/2+dl*za-T, za, prev
def end(tau, dl, z):
    b = z*z+dl; q = tau*z+b*b
    return None if q.contains(acb(0)) else up(abs(tau*z+4*z*z*b)/(4*abs(q)**(arb(3)/2)))
# ---- bounds on cells s0 <= |s| <= s1, |arg s| <= CH, straight path in ln z from Ra e^{i th} to -z0
def row(tau, dl, th, Ra, z0, CH, n1=100, n2=500):
    ctx.prec = 64; chs = [(-I*arb(CH)).exp(), (I*arb(CH)).exp()] if CH else [acb(1)]; r0 = ray(tau, dl, th, Ra, chs, n1)
    if r0 is None: return None
    V, S, za, prev = r0; dz = acb(arb(z0).log(), arb.pi())-za; h = dz/n2; ah = up(abs(h)); ah3 = ah**3/24; L = min(lo((c*S).imag) for c in chs)
    dlo, dhi, vc, os = np.zeros(n2), np.zeros(n2), np.zeros(n2), np.zeros(n2)
    for i in range(n2):
        z = (za+dz*arb((i+.5)/n2, .5/n2*1.0000001)).exp(); b = z*z+dl; q = tau*z+b*b; k = q/(prev*prev)
        if not (k.real > 0): return None
        r = prev*k.sqrt(); q1 = tau*z+4*z*z*b; q2 = tau*z+16*z**4+8*dl*z*z
        zm = (za+dz*(arb(2*i+1)/(2*n2))).exp(); bm = zm*zm+dl; km = (tau*zm+bm*bm)/(prev*prev); rm = prev*km.sqrt(); prev = rm.mid()
        rem = up(abs(q2/(2*r)-q1*q1/(4*q*r)))*ah3; vc[i] = up(abs(num(tau, dl, z, b)/(q*q*r)))*ah           # midpoint rule, remainder |h|^3/24 sup|(sqrt q)''|
        inc = [(c*rm*h).imag for c in chs]; dlo[i] = min(lo(x) for x in inc)-rem; dhi[i] = max(up(x) for x in inc)+rem; os[i] = up(abs(r))*ah
    G = end(tau, dl, acb(-arb(z0)))
    if G is None or not (math.isfinite(L+V+G) and all(np.isfinite(x).all() for x in (dlo, dhi, vc, os))): return None
    # for |arg s| <= CH an extremum of Im(e^{i chi} A) may lie inside; it exceeds the end values by at most |A| (1 - cos CH) <= |A| CH^2/2
    ins = (up(abs(S))+os.sum())*CH*CH*1.0001
    return L, V, G, dlo, dhi, vc, os, ins
def bnd(r, s0, s1):
    """upper bounds of |X||z X'|/|W| for arrays s0 <= |s| <= s1"""
    L, V, G, dlo, dhi, vc, os, ins = r; s0 = np.asarray(s0, float); s1 = np.asarray(s1, float); v = V/s0
    with np.errstate(all='ignore'):
        f = np.exp(v-(s0*L if L > 0 else s1*L)); p, m = (1+v/2)*f, v/2*f
        for a, b, c, o in zip(dlo, dhi, vc, os):
            c = c/s0/2*np.exp(2*s1*o); k = np.expm1(2*c)/2; t = k*(p+m)
            p, m = np.exp(-(s0*a if a > 0 else s1*a))*(p+t), np.exp(s1*b if b > 0 else s0*b)*(m+t)
        out = (p+m)**2*(1+G/s0)*np.exp(s1*ins)*1.00001
    return np.where(np.isfinite(out), out, 1e300)
# ---- bounds for every real s > 0, path with way points: |X||z X'| <= W ((1+V/s) e^{(V+C)/s})^2 (1+G/s) e^{2 s R}
def rrow(tau, dl, o, n1=100, n2=500):
    """o = (th, Ra, [(ln|z|, arg z), ...], ln z0). R, V+C, V, G or None"""
    th, Ra, ways, l0 = o; ctx.prec = 64; r0 = ray(tau, dl, th, Ra, [acb(1)], n1)
    if r0 is None: return None
    V, S, za, prev = r0; L = lo(S.imag); TV = 0.; C = 0.
    for w in list(ways)+[None]:
        zb = acb(arb(l0), arb.pi()) if w is None else acb(arb(w[0]), arb(w[1])); dz = zb-za; ah = up(abs(dz))/n2
        for i in range(n2):
            z = (za+dz*arb((i+.5)/n2, .5/n2*1.0000001)).exp(); b = z*z+dl; q = tau*z+b*b; k = q/(prev*prev)
            if not (k.real > 0): return None
            r = prev*k.sqrt(); prev = r.mid(); C += up(abs(num(tau, dl, z, b)/(q*q*r)))*ah; TV += up(abs((r*dz).imag))/n2
        za = zb
    G = end(tau, dl, acb(-arb(l0).exp()))
    if G is None: return None
    out = ((TV-L)+1e-5*(abs(TV)+abs(L)), (V+C)*1.00001, V*1.00001, G*1.00001)
    return out if all(math.isfinite(x) for x in out) else None
def con(r, s): return ((1+r[2]/s)*math.exp(min(r[1]/s, 340)))**2*(1+r[3]/s)*1.0001          # decreasing in s
