"""Floating point checks of the formulas and numbers of the paper (no error bounds; no theorem uses them). M = 1.
usage: python3 check_kerr.py formulas | spin08 | ends
Every group contains wrong variants that must be detected."""
import sys, math, time
import numpy as np
from modes import Hole, ang, mode, interior, exterior, arb
bad = []; t0 = time.time()
def test(name, passed): print(('ok      ' if passed else 'FAILED  ')+name, '%.0fs' % (time.time()-t0), flush=True); bad.extend([] if passed else [name])
fl = lambda v: float(v.mid())
def K_axis(a, n, pan, both=False):
    """K on the axis by (7), Gauss-Legendre nodes in w, sum over l until the terms are negligible"""
    gx, gw = np.polynomial.legendre.leggauss(n); h = Hole(repr(a)); km = float(h.km); top = 36*km/(2*np.pi); e = np.linspace(0, top, pan+1); tot = neg = 0.; L = 60
    for p, q in zip(e[:-1], e[1:]):
        for x, g in zip(gx, gw):
            w = (p+q)/2+(q-p)/2*x; Es = ang(a*w, L); small = 0
            for l in range(L):
                tau, r2, S2, e1, _, _ = mode(h, l, w, Es); f = (q-p)/2*g*S2; tot += f*e1/2; neg += f*w*tau/np.expm1(2*np.pi*w/km); small = small+1 if abs(e1)*S2 < 1e-13 else 0
                if small >= 2: break
    c = 1/(4*np.pi**2*2*float(h.rm)); return (c*tot, c*neg) if both else c*tot
def K_small(a, N):
    """K on the axis for small spin: nodes in ln w up to 6 kappa_-, precision growing with w; tau = 1 where w > 1.3 l + 4 (far above the barrier)"""
    from flint import ctx
    gx, gw = np.polynomial.legendre.leggauss(N); h = Hole(repr(a)); km = float(h.km); top = 6*km; e = list(np.log([.01, .04, .1, .2, .35, .55, .8, 1.2])); q = e[-1]; k = max(2, math.ceil((math.log(top)-q)/.45)); e += list(q+(math.log(top)-q)*np.arange(1, k+1)/k); tot = 0.; old = ctx.prec
    for p, q in zip(e[:-1], e[1:]):
        for x, g in zip(gx, gw):
            w = math.exp((p+q)/2+(q-p)/2*x); ctx.prec = 200+int(14*w); L = int(12+3*w**.5+9*(2/a)**.5+min(3*w, 60)); Es = ang(a*w, L); nn = 1/math.expm1(2*math.pi*w/km); small = 0; s = 0.
            for l in range(L):
                E = arb(float(Es[0][l])); W = arb(w); R2 = interior(h, E, W)[1]; d = fl((R2*R2.conjugate()).real-1/((2*arb.pi()*W/h.km).exp()-1)); tau = 1. if w > 1.3*l+4 else exterior(h, E, W, l)[0]
                v = float(Es[1][l])*w*tau*d; s += v; small = small+1 if abs(v) < 1e-7*(abs(s)+1e-12*nn) and tau < 1.1 else 0
                if small >= 3 or tau < 1e-9: break
            tot += g*(q-p)/2*w*s
    ctx.prec = old; return tot/(4*math.pi**2*2*float(h.rm))
def general(rp, rm, a, m, w, E):
    """six-term form (5) and closed form (6) for any m, double precision, independent of modes.py; a = 0 with r_- > 0 is the charged hole"""
    from scipy.integrate import solve_ivp
    A = lambda r: r*r+a*a; D = lambda r: (r-rp)*(r-rm); K = lambda r: w*A(r)-a*m; d = rp-rm; kp, km = d/(2*A(rp)), d/(2*A(rm)); wp, wm = w-m*a/A(rp), w-m*a/A(rm); P = lambda r: E*D(r)-K(r)**2
    def frob(r0, d1, z, sg):
        k = K(r0); rho = 1j*sg*k/d1; P1 = E*d1-4*k*w*r0; c1 = (P1-2*d1*rho*rho-d1*rho)/(d1*d1*(1+2*rho)); f = np.exp(rho*np.log(abs(z)))/np.sqrt(A(r0)); return np.array([f*(1+c1*z), f*(d1*rho+z*(rho+d1*c1*(rho+1)))])
    def go(r1, r2, u): return solve_ivp(lambda r, y: [y[1]/D(r), P(r)*y[0]/D(r)], (r1, r2), u.astype(complex), method='DOP853', rtol=1e-12, atol=1e-14).y[:, -1]
    W = lambda f, g: f[0]*g[1]-f[1]*g[0]; e = 1e-6*d; mid = (rp+rm)/2; u = go(rp-e, mid, frob(rp, d, -e, -1)); v = go(rm+e, mid, frob(rm, -d, e, -1)); vb = v.conj(); T2 = W(u, vb)/W(v, vb); R2 = W(u, v)/W(vb, v)
    r = 60/w; U = go(rp+e, r, frob(rp, d, e, -1)); b = [1.]; g, dg = 1/r, -1/r**2
    for n in range(1, 25):
        t = (n*(n-1)-E)*b[n-1]
        if n > 1: t -= (n-1)**2*(rp+rm)*b[n-2]+2j*(w*a*a-a*m)*(n-1)*b[n-2]
        if n > 2: t += rp*rm*(n-1)*(n-2)*b[n-3]
        b.append(t/(2j*w*n)); g += b[n]*r**(-n-1); dg += -(n+1)*b[n]*r**(-n-2)
    oo = np.array([g, 1j*K(r)*g+D(r)*dg]); aa = W(U, oo)/2j; R = -(W(U.conj(), oo)/2j/aa); tau = 1-abs(R)**2; x, y = np.pi*wm/km, np.pi*wp/kp; t2, r2 = abs(T2)**2, abs(R2)**2
    six = wm**2/wp*((r2+abs(R)**2*t2)/np.tanh(y)+2*(R*T2*R2).real/np.sinh(y)+tau*t2)-wm/np.tanh(x); return six, 2*wm*tau*(wm/wp*r2-1/np.expm1(2*x)), 2*wm*tau*(wm/wp*r2-1/np.expm1(2*y)), max(abs(wm/np.tanh(x)), abs(wm**2/wp*tau*t2), abs(wm**2/wp*(r2+abs(R)**2*t2)/np.tanh(y)))
def precise(a, m, w, E, prec, tol):
    """both forms for any m with the power series of modes.py, working precision prec bits, series tolerance tol; returns (six-term form, closed form, size of the single terms)"""
    import modes
    from flint import ctx
    old = ctx.prec, modes.TOL; ctx.prec = prec; modes.TOL = tol
    try:
        h = Hole(a); h.am = h.a*m; w = arb(w); E = arb(E); wp, wm = w-h.am/h.Ap, w-h.am/h.Am; T2, R2 = interior(h, E, w); tau, R = exterior(h, E, w, abs(m)); x, y = arb.pi()*wm/h.km, arb.pi()*wp/h.kp
        t2, r2, rr = [(z*z.conjugate()).real for z in (T2, R2, R)]; tau = 1-rr; A = wm*wm/wp*y.coth()*(r2+rr*t2); B = 2*wm*wm/wp*(R*T2*R2).real/y.sinh(); C = wm*wm/wp*tau*t2; D = wm*x.coth()
        six = A+B+C-D; closed = 2*wm*tau*(wm/wp*r2-1/((2*x).exp()-1)); return six.mid(), closed.mid(), max(abs(float(v.mid())) for v in (A, B, C, D))
    finally: ctx.prec, modes.TOL = old
def formulas():
    d1 = d2 = d3 = d4 = 0.; w1 = w2 = 1e9
    for a in ('.8', '.5', '.95'):
        h = Hole(a)
        for l, w in ((0, .05), (0, .3), (1, .3), (2, .6), (3, 1.)):
            tau, r2, S2, e1, e2, fluxdiff = mode(h, l, w); d1 = max(d1, abs(e1-e2)/abs(e2)); d2 = max(d2, abs(fluxdiff)); km, kp = fl(h.km), fl(h.kp); x, y = math.pi*w/km, math.pi*w/kp
            wrong = 2*w*tau*(r2-1/math.expm1(2*y)); w1 = min(w1, abs(wrong-e2)/abs(e2)); w2 = min(w2, abs(e1/tau-e2)/abs(e2)) if tau < .9 else w2
            Es = ang(float(a)*w, l+1); E = arb(float(Es[0][l])); T2, R2 = interior(h, E, arb(w)); _, R = exterior(h, E, arb(w), l); T2, R2, R = [complex(fl(z.real), fl(z.imag)) for z in (T2, R2, R)]
            aU = math.exp(-y/2)*R2.conjugate()+math.exp(y/2)*R*T2; aD = math.exp(y/2)*R2.conjugate()+math.exp(-y/2)*R*T2
            fU = abs(R)**2*math.exp(x)*math.sinh(y)/math.sinh(x); fD = math.sinh(y)*(2*tau*r2+(1-tau)*math.exp(-x)/math.sinh(x)); d3 = max(d3, abs(abs(aU)**2-fU)/(fU+1e-9*abs(T2)**2*math.exp(y))); d4 = max(d4, abs(abs(aD)**2-fD)/fD)
    print('largest relative differences %.1e %.1e %.1e %.1e; wrong variants differ at least by %.1e %.1e' % (d1, d2, d3, d4, w1, w2))
    test('closed form (6) = six-term form (5), m = 0, 15 points', d1 < 1e-9); test('flux relation 1-|R|^2 = tau', d2 < 1e-9); test('coefficient (13) of the upper path', d3 < 1e-6); test('coefficient (15) of the lower path', d4 < 1e-6)
    test('control: Planck factor with kappa_+ is detected', w1 > 1e-4); test('control: closed form without tau is detected', w2 > 1e-4)
    print("both forms for m != 0 at three precisions; the size of the single terms shows the cancellation")
    for name, m, w, E in (("m = 1, superradiant", 1, ".15", "2.1"), ("m = 1", 1, ".45", "2.1"), ("m = -1", -1, ".3", "2.6"), ("m = 2", 2, ".35", "5.8")):
        rel = []
        for prec, tol in ((80, 1e-16), (140, 1e-28), (220, 1e-44)):
            s, c, size = precise(".8", m, w, E, prec, tol); rel.append(abs(float(((s-c)/c).mid()))); print("%-20s %3d bits: six-term %s  closed %s  relative difference %.1e  single terms %.2g" % (name, prec, s.str(18, radius=False), c.str(18, radius=False), rel[-1], size))
        test("closed form with high precision, "+name, rel[2] < 1e-20 and rel[2] < 1e-6*max(rel[0], 1e-16))
    print("the same in double precision with an independent program; the difference is compared with the size of the single terms")
    for name, q in (('m = 1, superradiant', (1.6, .4, .8, 1, .15, 2.1)), ('m = 1', (1.6, .4, .8, 1, .45, 2.1)), ('m = -1', (1.6, .4, .8, -1, .3, 2.6)), ('m = 2', (1.6, .4, .8, 2, .35, 5.8)), ('charged hole, l = 0', (1.6, .4, 0, 0, .2, 0.)), ('charged hole, l = 1', (1.6, .4, 0, 0, .3, 2.))):
        s, c, wr, size = general(*q); print(name, "%.10g %.10g single terms %.2g" % (s, c, size)); test("closed form, "+name, abs(s-c) < 1e-9*size); test("control: wrong temperature, "+name, abs(s-wr) > 1e3*max(abs(s-c), 1e-12*size))
def spin08():
    K, neg = K_axis(.8, 12, 6, True); print('K(0.8) = %.6g, thermal part %.6g' % (K, neg)); test('K at a = 0.8 M agrees with the printed value 3.013e-5 of arXiv:2203.08502', abs(K-3.013e-5) < 2e-8)
    test('control: without the reflection term the value is far off', abs(-neg-3.013e-5) > 1e-4); u, v = K_axis(.85, 10, 5), K_axis(.875, 10, 5); print('K(0.85) = %.4g, K(0.875) = %.4g' % (u, v)); test('change of sign between 0.85 and 0.875', u > 0 > v)
def ends():
    r = []
    for a in (.99, .999, .9999): km = math.sqrt(1-a*a)/(2*(1-math.sqrt(1-a*a))); K = K_axis(a, 10, 5); r.append(K/(-km**4/(480*math.pi**2))); print('a = %g: K = %.5g, K/law = %.5f' % (a, K, r[-1]), flush=True)
    test('near a = M the quotient K/law tends to 1', abs(r[2]-1) < abs(r[1]-1) < abs(r[0]-1) and abs(r[2]-1) < .2); test('control: a law with twice the constant is detected', abs(r[2]/2-1) > .3)
    s = []
    for a in (.2, .15): K = K_small(a, 6); s.append(K*a**7); print('a = %g: K a^7 = %.5g' % (a, s[-1]), flush=True)
    C0 = -1.0852e-4; q = [(v-C0)/a for v, a in zip(s, (.2, .15))]; print('(K a^7 - C_0)/a:', q); test('small spin: K a^7 = C_0 + O(a)', abs(q[0]/q[1]-1) < .1); test('control: a^6 K does not fit', abs((s[0]/.2-C0)/(s[1]/.15-C0)*.15/.2-1) > .3); test('K < 0 at a = 0.2 M', s[0] < 0)
{'formulas': formulas, 'spin08': spin08, 'ends': ends}[sys.argv[1]]()
print('RESULT', sys.argv[1]+':', 'ALL AS EXPECTED' if not bad else 'NOT AS EXPECTED'); sys.exit(1 if bad else 0)
