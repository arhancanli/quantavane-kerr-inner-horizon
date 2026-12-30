"""Radial and angular solutions on Kerr with M = 1, m = 0; floating point (200 bits), midpoints only, no error bounds.
X_ss = P X, d/ds = D d/dr, D = r^2 - 2r + a^2, P = E D - w^2 (r^2+a^2)^2. Power series at r_+, r_-, ordinary points and infinity."""
import numpy as np
from flint import acb, arb, ctx
ctx.prec = 200; TOL = 1e-40
num = lambda z: float(abs(z).mid())
def ang(c, n):
    """eigenvalues E_l(c), l<n, of -(1/sin)d sin d + c^2 sin^2, and S_l(0)^2 (int S^2 sin = 1)"""
    N = n+30+int(1.5*abs(c)); L = np.arange(N); b = L[1:]/np.sqrt(4.*L[1:]**2-1); J = np.diag(b, 1)+np.diag(b, -1)
    J2 = (np.diag(np.append(b, (N)/np.sqrt(4.*N*N-1)), 1)[:N, :N]); J2 = J@J; J2[-1, -1] += (N/np.sqrt(4.*N*N-1))**2
    A = np.diag(L*(L+1.))+c*c*(np.eye(N)-J2); E, V = np.linalg.eigh(A); p = np.sqrt((2*L+1)/2.)
    return E[:n], (p@V[:, :n])**2
class Hole:
    def __init__(h, a):
        h.a = arb(str(a)) if not isinstance(a, arb) else a; h.a2 = h.a*h.a; d = (1-h.a2).sqrt(); h.rp = 1+d; h.rm = 1-d; h.d = 2*d; h.am = arb(0)            # a m, zero on the axis
        h.Ap = 2*h.rp; h.Am = 2*h.rm; h.kp = h.d/(2*h.Ap); h.km = h.d/(2*h.Am)
    def rs(h, r): return r+(abs(r-h.rp)).log()/(2*h.kp)-(abs(r-h.rm)).log()/(2*h.km)
def Pcoef(h, r0, E, w):
    """Taylor coefficients of P at r0"""
    D = [r0*r0-2*r0+h.a2, 2*r0-2, arb(1)]; B = [w*(r0*r0+h.a2)-h.am, 2*w*r0, w]
    q = [B[0]*B[0], 2*B[0]*B[1], B[1]*B[1]+2*B[0]*B[2], 2*B[1]*B[2], B[2]*B[2]]
    return [(E*D[i] if i < 3 else 0)-q[i] for i in range(5)]
def frob(h, r0, d1, E, w, z, sg):
    """(X, X_s) at r0+z of the solution |z|^(sg i w (r0^2+a^2)/d1) (1+...)/sqrt(r0^2+a^2)  (exponent sign sg: e^{sg i w r_*} up to phase)"""
    P = Pcoef(h, r0, E, w); A = r0*r0+h.a2; rho = acb(0, 1)*sg*(w*A-h.am)/d1; c = [acb(1)]; v = [d1*rho]; X = acb(1); Y = d1*rho; pw = arb(1); n = small = 0
    while small < 6:
        n += 1; s = rho+n; pw = (pw*z).mid(); S = sum((P[k]*c[n-k] for k in range(1, min(4, n)+1)), acb(0))
        cn = ((S-(s-1)*v[n-1]-d1*s*(s-1)*c[n-1])/(d1*d1*s*s-P[0])).mid(); c.append(cn); vn = (d1*s*cn+(s-1)*c[n-1]).mid(); v.append(vn)
        X = (X+cn*pw).mid(); Y = (Y+vn*pw).mid(); small = small+1 if num(cn*pw)+num(vn*pw) < TOL else 0
        if n > 4000: raise ArithmeticError
    f = (rho*abs(z).log()).exp()/A.sqrt(); return (X*f).mid(), (Y*f).mid()
def step(h, r0, z, E, w, X, Y):
    """Taylor step r0 -> r0+z for (X, X_s)"""
    D0 = r0*r0-2*r0+h.a2; D1 = 2*r0-2; P = Pcoef(h, r0, E, w); D2 = [D0*D0, 2*D0*D1, D1*D1+2*D0, 2*D1, arb(1)]; DD = [D0*D1, 2*D0+D1*D1, 3*D1, arb(2)]
    c = [X, Y/D0]; pw = z; SX = X+c[1]*z; Sd = c[1]; n = 0; small = 0
    while small < 6:
        t = sum((P[k]*c[n-k] for k in range(0, min(4, n)+1)), acb(0))-sum((DD[k]*(n-k+1)*c[n-k+1] for k in range(0, min(3, n)+1)), acb(0))-sum((D2[k]*(n-k+2)*(n-k+1)*c[n-k+2] for k in range(1, min(4, n)+1)), acb(0))
        cn = (t/(D2[0]*(n+2)*(n+1))).mid(); c.append(cn); Sd = (Sd+(n+2)*cn*pw).mid(); pw = (pw*z).mid(); SX = (SX+cn*pw).mid(); n += 1
        small = small+1 if num(cn*pw)*(n+2) < TOL*(num(SX)+1e-30) else 0
        if n > 3000: raise ArithmeticError
    r = r0+z; return r.mid(), SX, (Sd*(r*r-2*r+h.a2)).mid()
def infin(h, E, w, r):
    """(X, X_s) of e^{i w r_*} sum b_n r^{-n-1}"""
    i = acb(0, 1); b = [acb(1)]; g = acb(1)/r; dg = -acb(1)/(r*r); pw = 1/r; best = 1e99; n = 0
    while True:
        n += 1; t = (n*(n-1)-E)*b[n-1]
        if n > 1: t = t-(2*(n-1)**2+2*i*(w*h.a2-h.am)*(n-1))*b[n-2]
        if n > 2: t = t+h.a2*(n-1)*(n-2)*b[n-3]
        bn = (t/(2*i*w*n)).mid(); b.append(bn); pw = (pw/r).mid(); s = num(bn*pw)*float(r.mid())
        if s < TOL: break
        if n > 40 and s > 1e6*best: raise ArithmeticError('asymptotic series')
        best = min(best, s); g = g+bn*pw; dg = dg-(n+1)*bn*pw/r
    f = (i*w*h.rs(r)).exp(); D = r*r-2*r+h.a2; return (g*f).mid(), ((i*(w*(r*r+h.a2)-h.am)*g+D*dg)*f).mid()
wr = lambda f, g: f[0]*g[1]-f[1]*g[0]
bar = lambda v: tuple(z.conjugate() for z in v)
def interior(h, E, w):
    """T2, R2 up to a common phase each: u_+^- = T2 u_-^- + R2 u_-^+"""
    rm = (h.rp+h.rm)/2; um = frob(h, h.rp, h.d, E, w, rm-h.rp, -1); vm = frob(h, h.rm, -h.d, E, w, rm-h.rm, -1); vp = bar(vm); W = wr(vm, vp)
    return wr(um, vp)/W, wr(um, vm)/wr(vp, vm)
def exterior(h, E, w, l):
    """tau, R"""
    r = h.rp+h.d*arb('.45'); um = frob(h, h.rp, h.d, E, w, h.d*arb('.45'), -1); fw = float(w.mid() if isinstance(w, arb) else w); R1 = max(60., 1.6*l*(l+1))/fw+30
    X, Y = um; r = r.mid()
    while float(r) < R1:
        z = min(.45*float(r-h.rp), 12/fw, R1-float(r)+1e-9); r, X, Y = step(h, r, arb(z), E, w, X, Y)
    up = infin(h, E, w, r); A = wr((X, Y), up)/2; tau = float((w*(w-h.am/h.Ap)/(A*A.conjugate()).real).mid()); B = wr(bar((X, Y)), up)/2; return tau, (-B/A).mid()
def mode(h, l, w, Es=None):
    """returns tau, |R2|^2, S^2, e (closed form), e (six-term form), 1-|R|^2-tau"""
    if Es is None: Es = ang(float(h.a.mid())*w, l+1)
    E = arb(float(Es[0][l])); S2 = float(Es[1][l]); w = arb(w); T2, R2 = interior(h, E, w); tau, R = exterior(h, E, w, l)
    x = arb.pi()*w/h.km; y = arb.pi()*w/h.kp; r2 = (R2*R2.conjugate()).real; t2 = (T2*T2.conjugate()).real; rr = (R*R.conjugate()).real
    e1 = 2*w*tau*(r2-1/((2*x).exp()-1)); e2 = w*(y.coth()*(r2+rr*t2)+2*(R*T2*R2).real/y.sinh()+(1-rr)*t2-x.coth())
    return tau, float(r2.mid()), S2, float(e1.mid()), float(e2.mid()), float((1-rr).mid())-tau
