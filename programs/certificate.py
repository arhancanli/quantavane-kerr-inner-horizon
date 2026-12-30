"""Proof with computer assistance of  I := int_0^oo W^2 Sum_n g_n(W) dW < 0, that is C_0 = (4/pi^2) I < 0 (Theorem 6 of the paper).

usage: python3 certificate.py JOB     JOB = tail | small | outer | panels-a | ... | panels-e | add | controls
Each JOB proves the upper bound in BUDGET for its part of the integral (the job "tail" proves the constants RATE, CONST that the other jobs use), prints
one line "RESULT ... PROVED" or "RESULT ... NOT PROVED", and ends with exit code 0 or 1. "add" adds the budgets with exact fractions. The jobs do not exchange data.

RANGES. sigma_n = (4n+2)^{2/3} W^{1/3}, delta_n = W/sigma_n = (W/(4n+2))^{2/3}. The statement needs 0 < W < oo and all n >= 0.
 W in (0,W0]    job small.  n with sigma < SC: |R|^2 <= (2 + SC^{3/2} + 2W + W^2)/W.  SC <= sigma < s1[-1]: table cells, delta <= W0/SC <= DSMALL (asserted).
                sigma >= s1[-1] >= SN (asserted): job tail, delta <= W0/SN <= DL (asserted).
 W in [W0,W1]   jobs panels. The panels have common end points; the list is built from W0 and ends at W1 (asserted). n < N: Gauss nodes; n >= N: job tail, sigma >= SN and
                delta <= DL on the whole panel (loop condition). Ellipse with semi-axes 1.25 d, 0.75 d: |arg W| <= phi, phi/3 <= CH, 2 phi/3 <= ARG (asserted); |sigma|, |delta| in the table (lookup raises an error if not).
 W in [W1,oo)   job outer.  delta <= DL: job tail, sigma >= W1/DL >= SN (asserted).  DL <= delta <= DH: boxes.  tau = (4n+2)/W <= TH: rho-plane boxes, TH^{-2/3} <= DH (asserted)."""
import sys, time, math
from fractions import Fraction
import numpy as np
from flint import acb, arb, ctx
from lg import box, row, bnd, rrow, con, up
from nodes import gball, planck
W0, W1 = 2e-4, 4.5                      # small frequencies, large frequencies
SN, DL, RATE, CONST = 14., .3, .55, 20. # job tail: |g_n(W)| <= CONST e^{-2 RATE sigma}/(2 sinh 2 pi W) for sigma >= SN, 0 <= delta <= DL
SC, DSMALL = .77, 3e-4                  # job small
DH, TH = 1.34, .75                      # job outer
G0, NS = 1.12, 48                       # sigma cells of the tables: from .08 to .08*1.12^48 = 18.4
s0 = .08*G0**np.arange(NS); s1 = s0*G0*(1+1e-12)
BUDGET = {'panels-e': '-2.70e-4', 'panels-d': '1.1e-5', 'panels-c': '1.2e-6', 'panels-b': '5e-7', 'panels-a': '5e-7', 'small': '1.6e-5', 'outer': '1e-5'}
GROUPS = {'panels-a': (0, 1), 'panels-b': (1, 2), 'panels-c': (2, 4), 'panels-d': (4, 9), 'panels-e': (9, 29)}
PI = math.pi; t0 = time.time()
# ---- tables: bounds of |X||z X'|/|W| on cells of |sigma| for boxes of delta, |arg sigma| <= CH, |arg delta| <= ARG
OPTS = [(a, b, c) for a, b in ((1.0, 2.6), (1.1, 2.1), (1.1, 1.7), (1.2, 1.8), (1.2, 2.4), (1.2, 1.5), (1.3, 1.6), (1.3, 2.2)) for c in (.15, .3, .45, .6, .75, .95, 1.15, 1.35, 1.6)]
probe = np.array([.12, .3, .8, 2., 5., 12.])
def choose(mid, CH, k=2):
    sc = [(bnd(r, probe, probe), o) for o in OPTS for r in [row(acb(1), mid, *o, CH, 30, 90)] if r is not None]; pick = []
    for j in range(len(probe)):
        for v, o in sorted(sc, key=lambda x: x[0][j])[:k]:
            if o not in pick: pick.append(o)
    return pick
def cells(dbox, CH, mid):
    best = np.full(NS, 1e300)
    for o in choose(mid, CH):
        w = np.zeros(NS)
        for d in dbox:
            r = row(acb(1), d, *o, CH)
            if r is None: w = None; break
            w = np.maximum(w, bnd(r, s0, s1))
        if w is not None: best = np.minimum(best, w)
    return best
def tab(d0, d1, ARG, CH):
    ym = d1*math.sin(ARG)*1.0001; k = max(1, math.ceil(2*ym/.03))
    return cells([box(d0*math.cos(ARG), d1, -ym+2*ym*j/k, -ym+2*ym*(j+1)/k) for j in range(k)], CH, acb((d0+d1)/2))
class Table:
    """rows of width .02 in |delta|, computed when needed"""
    def __init__(t, ARG, CH): t.ARG, t.CH, t.rows = ARG, CH, {}
    def look(t, sa, sb, da, db):
        i0, i1 = max(0, math.floor(da/.02-1e-9)), math.floor(db/.02+1e-9); j0 = math.floor(math.log(sa/.08)/math.log(G0)-1e-9); j1 = math.floor(math.log(sb/.08)/math.log(G0)+1e-9)
        if j0 < 0 or j1 >= NS: raise ValueError('sigma outside the table')
        for i in range(i0, i1+1):
            if i not in t.rows: t.rows[i] = tab(.02*i, .02*(i+1), t.ARG, t.CH)
        return max(t.rows[i][j0:j1+1].max() for i in range(i0, i1+1))
# ---- search for paths (floating point; it only proposes, rrow decides)
def fpath(tau, dl, x, n=70):
    th, Ra = x[0], x[1]
    if not (.2 < th < 1.5 and 1.35 < Ra < 5): return None
    e = np.exp(1j*th); t = (np.arange(200)+.5)/200/Ra; b = 1+dl*t*t/e**2; c3 = tau*t**3/e**3; q = b*b+c3; r = np.sqrt(q); q1 = c3+4+4*dl*t*t/e**2; q2 = c3+16+8*dl*t*t/e**2
    if (q.real <= .2).any() or ((r*e*e).imag < .03).any(): return None
    V = (abs((5*q1**2/q**2/16-q2/q/4)/r)*t).mean()/Ra; T = (tau/e/(r+b)).mean()/Ra; za = math.log(Ra)+1j*th; L = (np.exp(2*za)/2+dl*za-T).imag; prev = np.exp(2*za)*np.sqrt((1+dl*np.exp(-2*za))**2+tau*np.exp(-3*za)); TV = C = 0.
    pts = [za]+[x[j]+1j*x[j+1] for j in range(2, len(x)-1, 2)]+[x[-1]+1j*PI]
    for a, c in zip(pts[:-1], pts[1:]):
        z = np.exp(a+(c-a)*(np.arange(n)+.5)/n); b = z*z+dl; q = tau*z+b*b; r = np.sqrt(q); sg = np.sign((r*np.conj(np.concatenate([[prev], r[:-1]]))).real); r = r*np.cumprod(sg); prev = r[-1]
        q1 = tau*z+4*z*z*b; q2 = tau*z+16*z**4+8*dl*z*z; C += abs((5*q1**2/q**2/16-q2/q/4)/r).mean()*abs(c-a); TV += abs((r*(c-a)).imag).mean()
    return TV-L, V+C
def search(tau, dl, s, iters, seed):
    rng = np.random.default_rng(seed); cand = np.roots([1, 0, 2*dl, tau, dl*dl]); ups = [z for z in cand if z.imag > 1e-6 and z.real > -1e-9] or [z for z in cand if z.imag > 1e-6] or [1j]; zr = max(ups, key=abs); a = math.log(abs(zr)); g = np.angle(zr)
    st = [[1.2, 1.5*max(1, abs(zr)), a-.05, g+.23, a-.325, g+.38, a-.6, g+.6, a-1.0, g+1.15, a-1.2]]
    for f in (.12, .2, .3): st.append([1.15, 1.6*max(1, abs(zr)), a+f, g+.1, a+f, g+.5, a+f, g+1.0, a+f, g+1.5, a+f])
    st.append([1.15, 1.6*max(1, abs(zr)), a+.15, g+.15, a+.1, g+.6, a, g+1.0, a-.1, g+1.5, a-.2]); pool = []
    def cost(x):
        r = fpath(tau, dl, x)
        if r is None or not (np.isfinite(r[0]) and np.isfinite(r[1])) or any(x[j+1] <= .2 or x[j+1] >= PI for j in range(2, len(x)-1, 2)): return 1e8
        return 2*s*r[0]+2.2*r[1]/s
    for x in st:
        x = np.array(x); f = cost(x); h = .15
        for k in range(iters):
            y = x+h*rng.normal(size=len(x))*(rng.random(len(x)) < .4); fy = cost(y)
            if fy < f: x, f = y, fy; h = min(h*1.3, .3)
            else: h = max(h*.985, .004)
        if f < 1e7: pool.append((f, x))
    pool.sort(key=lambda p: p[0]); return [(float(x[0]), float(x[1]), [(float(x[j]), float(x[j+1])) for j in range(2, len(x)-1, 2)], float(x[-1])) for f, x in pool]
PREV = []
def cert(bx, tau, dl, s, iters=2500, good=lambda L: True):
    """bounds (R, V+C, V, G) on every box of the list bx for one path; paths from the search, then paths used before"""
    for seed in (1, 2, 3):
        for o in search(tau, dl, s, iters, seed)+PREV[::-1][:3]:
            L = []
            for t, d in bx:
                r = rrow(t, d, o)
                if r is None: break
                L.append(r)
            if len(L) == len(bx) and good(L): PREV.append(o); return L
    return None
def esum(sN, W): return math.exp(-2*RATE*sN)*(1+.375*W**-.5*math.sqrt(sN)/(2*RATE-1/(2*sN)))*1.00001      # >= Sum over n with sigma_n >= sN of e^{-2 RATE sigma_n}; decreasing in W and sN
def mom(e, a): return math.exp(-e*W1)*(a*(W1**3/e+3*W1**2/e**2+6*W1/e**3+6/e**4)+(W1**2/e+2*W1/e**2+2/e**3))*1.00001      # int_{W1}^oo W^2 (a W + 1) e^{-e W} dW
def say(*a): print(*a, '%.0fs' % (time.time()-t0), flush=True)
def finish(job, value):
    ok = math.isfinite(value) and Fraction(value) <= Fraction(BUDGET[job]); say('RESULT %s: upper bound %.6e, budget %s, %s' % (job, value, BUDGET[job], 'PROVED' if ok else 'NOT PROVED')); sys.exit(0 if ok else 1)
# ---- jobs
def job_tail():
    ok = True; nb = round(DL/.02); assert abs(nb*.02-DL) < 1e-12
    for i in range(nb):
        L = cert([(acb(1), box(.02*i+.004*j, .02*i+.004*(j+1))) for j in range(5)], 1., .02*i+.01, SN, good=lambda L: max(r[0] for r in L) <= -RATE and max(con(r, SN) for r in L) <= CONST)
        ok = ok and L is not None; say('delta in [%.2f,%.2f]:' % (.02*i, .02*(i+1)), 'no path' if L is None else 'rate %.3f const %.3g' % (-max(r[0] for r in L), max(con(r, SN) for r in L)))
    say('RESULT tail: |g_n| <= %g e^{-%g sigma}/(2 sinh 2 pi W) for sigma >= %g, delta <= %g: %s' % (CONST, 2*RATE, SN, DL, 'PROVED' if ok else 'NOT PROVED')); sys.exit(0 if ok else 1)
def job_small():
    assert W0/SC <= DSMALL and W0/SN <= DL and s1[-1] >= SN
    j1 = max(j for j in range(NS) if s0[j] <= SC); a = SC**1.5; c1 = 2+a+2*W0+W0*W0                    # the cells from j1 on cover sigma >= SC
    C1 = c1*(a/4*(2/3)*W0**1.5+.5*W0**2/2)                                                              # number of n with sigma_n < SC: at most SC^{3/2} W^{-1/2}/4 + 1/2
    B0 = cells([box(0, DSMALL)], 0., acb(DSMALL/2)); rows = []
    for s in (1.5, 4., 14.): rows += cert([(acb(1), box(0, DSMALL))], 1., DSMALL/2, s) or []
    B = [min([float(B0[j])]+[con(r, float(s0[j]))*math.exp(2*r[0]*float(s0[j] if r[0] < 0 else s1[j])) for r in rows]) for j in range(NS)]
    C2 = sum(B[j]*((s1[j]**1.5-s0[j]**1.5)/4*(2/3)*W0**1.5+W0**2/2) for j in range(j1, NS))/(4*PI); se = float(s0[-1]*G0)
    C3 = CONST/(4*PI)*math.exp(-2*RATE*se)*(W0**2/2+.375*math.sqrt(se)/(2*RATE-1/(2*se))*(2/3)*W0**1.5)
    say('sigma < %g: %.3g   cells: %.3g   sigma > %.2f: %.3g   cell bounds' % (SC, C1, C2, se, C3), ['%.2g' % B[j] for j in range(j1, NS, 3)]); finish('small', (C1+C2+C3)*1.0001)
def best(bx, tau, dl, s, value, target=2e-7):
    """smallest value(bounds) over the paths of several searches; stops at the first value <= target"""
    v = 1e300
    for seed in range(1, 9):
        for o in search(tau, dl, s, 1500, seed)+PREV[::-1][:3]:
            L = []
            for t, d in bx:
                r = rrow(t, d, o)
                if r is None: break
                L.append(r)
            if len(L) == len(bx):
                w = value(L)
                if w < v: v = w; PREV.append(o)
                if v <= target: return v
    return v
def job_outer():
    assert W1/DL >= SN and TH**(-2/3) <= DH; fac = 1/(1-math.exp(-4*PI*W1)); D1 = D2 = 0.
    nt = round(TH/.15); nd = round((DH-DL)/.04); assert abs(nt*.15-TH) < 1e-12 and abs(nd*.04+DL-DH) < 1e-12
    def rho(L): E = 2*PI-2*max(r[0] for r in L); return fac*max(con(r, W1) for r in L)*mom(E, .19) if E > .1 else 1e300           # number of n with 4n+2 <= TH W: at most .19 W + 1
    for i in range(nt):
        D1 += best([(box(.15*i+.0125*j, .15*i+.0125*(j+1)), acb(1)) for j in range(12)], .15*i+.075, 1., W1, rho); say('rho-plane, tau from %.2f: sum so far %.3g' % (.15*i, D1))
    for i in range(nd):
        a0 = DL+.04*i
        def zp(L):
            v = 0.
            for j, r in enumerate(L):
                d0, d1 = a0+.005*j, a0+.005*(j+1); e = 2*PI-2*max(r[0]/d0, r[0]/d1); v += fac*con(r, W1/d1)*mom(e, (d0**-1.5-d1**-1.5)/4*1.00001) if e > .1 else 1e300     # number of n with delta_n in the box: at most a W + 1
            return v
        D2 += best([(acb(1), box(a0+.005*j, a0+.005*(j+1))) for j in range(8)], 1., a0+.02, W1/(a0+.02), zp); say('delta from %.2f: sum so far %.3g' % (a0, D2))
    D3 = fac*CONST*mom(2*PI, 1.)*esum(W1/DL, W1); say('parts %.3g %.3g %.3g' % (D1, D2, D3)); finish('outer', (D1+D2+D3)*1.0001)
def edges():
    e = [W0]
    while e[-1]*1.6 < .26: e.append(e[-1]*1.6)
    while e[-1]*1.25 < W1: e.append(e[-1]*1.25)
    return e+[W1] if e[-1] < W1 else e
def panel(p, q, TT, g=gball):
    """upper bound of the integral of W^2 Sum_n g_n over [p,q]: (value, message)"""
    cf, df = (p+q)/2, (q-p)/2; c_d = cf/df; phi = math.atan(.75/math.sqrt(c_d*c_d-1.5625))*1.0001; T = next(t for t in TT if phi/3 <= t.CH and 2*phi/3 <= t.ARG)       # largest |arg W| on the ellipse
    xa, xb = (cf-1.25*df)*.999999, (cf+1.25*df)*1.000001; N = 1
    while not (p**(1/3)*(4*N+2)**(2/3) >= SN*1.000001 and q**(2/3)/(4*N+2)**(2/3) <= DL*.999999): N += 1
    M = 0.
    for n in range(N): kn = (4*n+2)**(2/3); M += T.look(xa**(1/3)*kn, xb**(1/3)*kn, xa**(2/3)/kn, xb**(2/3)/kn)
    M *= xb**2/(2*math.sinh(2*PI*xa)); m = next(k for k in (14, 20, 28, 40, 56, 80) if 8*M*2.**(1-2*k)*df < 1e-7)
    eq = 8*M*2.**(1-2*m)*df*1.00001; eb = q*q*(q-p)*CONST*esum(p**(1/3)*(4*N+2)**(2/3)*.999999, p)/(2*math.sinh(2*PI*p))*1.00001
    ctx.prec = 440; c, d = (arb(p)+arb(q))/2, (arb(q)-arb(p))/2; Ws = [(c+d*x, w) for x, w in (arb.legendre_p_root(m, j, weight=True) for j in range(m))]; S = arb(0)
    for W, w in Ws:
        s = arb(0)
        for n in range(N): s += g(n, W)
        S += w*W*W*s
    S = S*d; return up(S)*(1 if up(S) > 0 else .9999999)+eq+eb, 'panel %.5f-%.5f N %d m %d nodes %s quadrature %.2g n-tail %.2g' % (p, q, N, m, S.str(8), eq, eb)
def tables(): return [Table(.0565, .0285), Table(.122, .061)]
def job_panels(job):
    e = edges(); assert e[0] == W0 and e[-1] == W1 and len(e) == 30 and sorted(GROUPS.values()) == [(0, 1), (1, 2), (2, 4), (4, 9), (9, 29)]
    a, b = GROUPS[job]; TT = tables(); tot = 0.
    for i in reversed(range(a, b)): v, s = panel(e[i], e[i+1], TT); tot += v; say(s)
    finish(job, tot+1e-12)
def job_add():
    s = sum(Fraction(v) for v in BUDGET.values()); print('sum of the budgets', {k: v for k, v in BUDGET.items()}, '=', float(s)); assert set(BUDGET) == set(GROUPS) | {'small', 'outer'}
    print('If every job has ended with PROVED: I <= %.4e, C_0 = (4/pi^2) I <= %.4e' % (float(s), 4/PI**2*float(s))); print('RESULT add: the sum is', 'NEGATIVE: PROVED' if s < 0 else 'NOT NEGATIVE: NOT PROVED'); sys.exit(0 if s < 0 else 1)
def job_controls():
    """checks that must pass, and wrong variants that must be detected"""
    from scipy.integrate import solve_ivp
    bad = []
    def test(name, passed): print(('ok      ' if passed else 'FAILED  ')+name, flush=True); bad.extend([] if passed else [name])
    def ode(n, W, mid=2.):                                                                              # double precision, no common code
        La = 2*W*(2*n+1); R = math.sqrt(400/W); b = [1., La/(2j*W)]
        for j in range(2, 12): b.append((La*b[j-1]+((j-1)**2-2j*W*(j-1))*b[j-2])/(2j*W*j))
        g = sum(c*R**(-j-1) for j, c in enumerate(b)); tg = -sum((j+1)*c*R**(-j-1) for j, c in enumerate(b)); l0 = math.log(1e-9)
        f = lambda t, y: [y[1], -(La*math.exp(t)+W*W*(1+mid*math.exp(2*t)+math.exp(4*t)))*y[0]]
        y = solve_ivp(f, (math.log(R), l0), [complex(g), complex(1j*W*(1+R*R)*g+tg)], method='DOP853', rtol=1e-12, atol=1e-14).y[:, -1]
        return abs(y[0]-y[1]/(1j*W))**2/4-1/math.expm1(4*PI*W)
    pts = [(0, .3), (2, .1), (5, .03), (1, .8)]; val = [float(gball(n, W).mid()) for n, W in pts]; print('node values', val)
    test('node values against an independent integration', all(abs(ode(n, W)-v) < 1e-7 for (n, W), v in zip(pts, val)))
    test('control: the equation with a wrong coefficient is detected', any(abs(ode(n, W, 1.9)-v) > 1e-5 for (n, W), v in zip(pts, val)))
    far = [(60, .1), (150, .03), (25, .5)];
    lim = [CONST*math.exp(-2*RATE*(4*n+2)**(2/3)*W**(1/3))/(2*math.sinh(2*PI*W)) for n, W in far]
    test('large n: |g_n| below the bound of the job tail', all((4*n+2)**(2/3)*W**(1/3) >= SN and up(abs(gball(n, W))) <= b for (n, W), b in zip(far, lim)))
    test('control: Planck factor with the wrong temperature is detected', all(up(abs(gball(n, W, thermal=lambda w: 1/((2*arb.pi()*w).exp()-1)))) > 100*b for (n, W), b in zip(far, lim)))
    test('control: a path that starts in the lower half plane is refused', rrow(acb(1), box(0, .02), (-1.2, 1.5, [], -1.2)) is None)
    TT = tables(); e = edges(); v, s = panel(e[16], e[17], TT); print(s); test('one panel: the integral is negative', v < 0)
    v, s = panel(e[16], e[17], TT, g=lambda n, W: -gball(n, W)); print(s); test('control: with the opposite sign the same bound is positive', v > 0)
    print('RESULT controls:', 'ALL AS EXPECTED' if not bad else 'NOT AS EXPECTED'); sys.exit(1 if bad else 0)
if __name__ == '__main__':
    j = sys.argv[1]
    {'tail': job_tail, 'small': job_small, 'outer': job_outer, 'add': job_add, 'controls': job_controls}.get(j, lambda: job_panels(j))()
