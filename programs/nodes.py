"""Arb ball for g_n(W) = |R_n(W)|^2 - 1/(e^{4 pi W}-1), W > 0 (the equation of Theorem 6 of the paper).

Near rho = 0: X = rho^{iW} sum c_j rho^j, (j^2 + 2iWj) c_j = -(La c_{j-1} + 2 W^2 c_{j-2} + W^2 c_{j-4}), La = 2W(2n+1). With a_j = c_j P^j and
K = La P + 2W^2P^2 + W^2P^4: |a_j| <= K max(|a_{j-1}|,...,|a_{j-4}|)/j^2, so from j^2 >= 2K on every group of four at least halves.
At infinity: X = e^{iW(ln rho + rho^2/2)} sum b_j rho^{-j-1}, 2iWj b_j = La b_{j-1} + ((j-1)^2 - 2iW(j-1)) b_{j-2}. The partial sum up to b_j leaves the residual
c0 rho^{-j} + c1 rho^{-j-1}. With E = |rho D'|^2 + Q |D|^2, Q = La rho + W^2(1+rho^2)^2 increasing, the error D of the partial sum has E(P)^{1/2} <= c0 P^{-j}/j + c1 P^{-j-1}/(j+1).
So |D| <= N Q^{-1/4}, |rho D'| <= N Q^{1/4}, N = (c0 P^{-j-1}/j + c1 P^{-j-2}/(j+1)) W^{-1/2}, because Q >= W^2 P^4. Every cut is allowed; the best one is taken."""
import math
from flint import acb, arb, ctx
def planck(W): return 1/((4*arb.pi()*W).exp()-1)
def gball(n, W, goal=1e-22, thermal=planck):
    W = W if isinstance(W, arb) else arb(W); f = float(W.mid()); k = 2*n+1; i = acb(0, 1)
    for wp2 in (90+8*f, 150+12*f, 230+16*f):
        ctx.prec = int(420+4*max(0., wp2-90)); La = 2*W*k; P = arb(math.sqrt(wp2/f))
        b = [acb(1)]; gg = 1/P*b[0]; tg = -gg; pw = 1/P; q14 = (La*P+W*W*(1+P*P)**2)**(arb(1)/4); best = None
        for j in range(1, 700):
            t = La*b[j-1]
            if j > 1: t += ((j-1)**2-2*i*W*(j-1))*b[j-2]
            b.append(t/(2*i*W*j)); pw = pw/P; gg += b[j]*pw; tg -= (j+1)*b[j]*pw
            N = float(((abs(La*b[j]+(j*j-2*i*W*j)*b[j-1])*pw/j+abs(((j+1)**2-2*i*W*(j+1))*b[j])*pw/P/(j+1))/W.sqrt()).upper())
            if best is None or N < best[0]: best = (N, gg, tg)
            if N < 1e-30 or (j > 20 and N > 1e4*best[0]): break
        if best[0] < goal: break
    else:
        raise ArithmeticError('far n=%d W=%g best %g' % (n, f, best[0]))
    N, gg, tg = best
    K = float((La*P+2*W*W*P**2+W*W*P**4).upper()); J = int(max(math.sqrt(2*K)+10, 40)); a = [acb(1)]; X = acb(1); Y = i*W; u1, u2, u4 = La*P, 2*W*W*P**2, W*W*P**4; j = 0
    while True:
        j += 1; t = u1*a[j-1]
        if j > 1: t += u2*a[j-2]
        if j > 3: t += u4*a[j-4]
        a.append(-t/(j*j+2*i*W*j)); X += a[j]; Y += (j+i*W)*a[j]
        if j > J and j*j >= 2*K:
            mx = max(float(abs(x).upper()) for x in a[-4:])
            if mx < 1e-45: break
    tl = 4*mx*(j+9+f); X += acb(arb(0, tl), arb(0, tl)); Y += acb(arb(0, tl), arb(0, tl))
    ph = (i*W*(P.log()+P*P/2)).exp(); eX = N/float(q14.lower())*1.000001; eY = N*float(q14.upper())*1.000001
    F = gg*ph+acb(arb(0, eX), arb(0, eX)); H = (i*W*(1+P*P)*gg+tg)*ph+acb(arb(0, eY), arb(0, eY)); wr = X*H-Y*F
    out = (wr.real**2+wr.imag**2)/(4*W*W)-thermal(W); ctx.prec = 64; return +out
