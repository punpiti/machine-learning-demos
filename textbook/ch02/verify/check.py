import math, statistics as st
# D-RAIN-12: x1 own past30 mm, x2 neighbour(SE) past30 mm, x3 RH %, y next60 mm
D=[(0.0,0.0,70,0.0),(0.0,0.4,78,0.0),(0.2,1.5,85,1.2),(1.0,3.0,90,4.5),
   (0.0,0.0,65,0.0),(0.0,2.0,88,0.0),(0.5,2.5,92,3.0),(0.0,0.6,None,0.3),
   (0.0,1.8,87,2.0),(0.0,0.0,72,0.0),(0.3,2.2,89,2.4),(0.0,0.6,80,0.0)]
lab=lambda y: 'R' if y>=0.1 else 'N'
print("labels",[lab(r[3]) for r in D], "nR",sum(lab(r[3])=='R' for r in D))
# EX-2.1.1 and EX-2.2.2 use the same observation time and the fourth rain record.
own_last_half_hour = D[3][0]
next_hour = D[3][3]
rain_before_prediction = 1.0
rain_after_target = 2.0
assert lab(next_hour) == 'R'
assert rain_before_prediction >= own_last_half_hour
assert math.isclose(rain_before_prediction + next_hour + rain_after_target, 7.5)
tr=D[:8]; va=D[8:10]; te=D[10:12]
# EX 2.1.2 threshold search on x2
for t in [0.5,1.0,1.5,2.0,2.5]:
    e=sum((('R' if r[1]>=t else 'N')!=lab(r[3])) for r in tr)
    ev=sum((('R' if r[1]>=t else 'N')!=lab(r[3])) for r in va)
    et=sum((('R' if r[1]>=t else 'N')!=lab(r[3])) for r in te)
    print("t",t,"train err",e,"val err",ev,"test err",et)
# missing fill
rh_tr=[r[2] for r in tr if r[2] is not None]; rh_all=[r[2] for r in D if r[2] is not None]
print("median RH train",st.median(rh_tr),"all",st.median(rh_all),"mean train",round(st.mean(rh_tr),2),"mean all",round(st.mean(rh_all),2))
# regression y=a*x2
for a in [0.5,1.0,1.5]:
    mae=sum(abs(r[3]-a*r[1]) for r in tr)/len(tr)
    maev=sum(abs(r[3]-a*r[1]) for r in va)/len(va)
    print("a",a,"train MAE",round(mae,4),"val MAE",round(maev,4))
# baselines
print("always N train err",sum(lab(r[3])!='N' for r in tr),"val",sum(lab(r[3])!='N' for r in va))
# memorizer: exact match of (x1,x2,x3) else majority N
def mem(r):
    for s in tr:
        if s[:3]==r[:3]: return lab(s[3])
    return 'N'
print("memo train err",sum(mem(r)!=lab(r[3]) for r in tr),"val err",sum(mem(r)!=lab(r[3]) for r in va))
# two-feature rule x2>=0.5 and x3>=h  (missing x3 -> treat as filled median train)
fill=st.median(rh_tr)
for h in [75,80,85]:
    f=lambda r:'R' if (r[1]>=0.5 and (r[2] if r[2] is not None else fill)>=h) else 'N'
    print("2feat h",h,"train",sum(f(r)!=lab(r[3]) for r in tr),"val",sum(f(r)!=lab(r[3]) for r in va),"test",sum(f(r)!=lab(r[3]) for r in te))
print("==== temporal")
T=[((0.0,1.5,85),'R'),((0.0,1.5,85),'R'),((0.5,2.5,90),'R'),((0.5,2.5,90),'R'),
   ((0.0,2.0,88),'R'),((0.0,2.0,88),'R'),((0.0,0.0,70),'N'),((0.0,0.0,70),'N')]
def memo(train,x):
    for s,l in train:
        if s==x: return l
    return 'N'
for name,tri,tei in [("alternate",[0,2,4,6],[1,3,5,7]),("time",[0,1,2,3],[4,5,6,7])]:
    trn=[T[i] for i in tri]; c=sum(memo(trn,T[i][0])==T[i][1] for i in tei)
    print(name,"memo test acc",c,"/",len(tei))
    # threshold x2>=1.0 rule (does not memorize)
    c2=sum((('R' if T[i][0][1]>=1.0 else 'N')==T[i][1]) for i in tei)
    print(name,"threshold x2>=1.0 acc",c2,"/",len(tei))
print("==== metrics")
TP,FN,FP,TN=5,2,4,89
n=TP+FN+FP+TN
acc=(TP+TN)/n; P=TP/(TP+FP); R=TP/(TP+FN); F=2*P*R/(P+R)
print(n,"acc",acc,"P",round(P,4),"R",round(R,4),"F1",round(F,4),"F1 alt",round(2*TP/(2*TP+FP+FN),4))
print("always N acc",(0+93)/100,"recall",0/7)
print("==== regression")
y=[0.0,1.2,4.5,0.3,2.0]; yh=[0.4,1.0,2.5,0.0,2.2]
e=[a-b for a,b in zip(y,yh)]
mae=sum(abs(v) for v in e)/len(e); rmse=math.sqrt(sum(v*v for v in e)/len(e))
print("err",[round(v,2) for v in e],"MAE",round(mae,4),"MSE",round(sum(v*v for v in e)/len(e),4),"RMSE",round(rmse,4))
print("==== diag two models same MAE")
y=[0.0,0.5,1.0,3.0,6.0]
mA=[0.6,1.1,1.6,2.4,5.4]  # errors spread evenly
mB=[0.0,0.5,1.0,3.0,3.0]  # misses heavy rain
for nm,m in [("A",mA),("B",mB)]:
    e=[a-b for a,b in zip(y,m)]
    print(nm,"resid",[round(v,2) for v in e],"MAE",round(sum(abs(v) for v in e)/5,4),"RMSE",round(math.sqrt(sum(v*v for v in e)/5),4))
print("==== score threshold")
sc=[0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
tl=['N','N','N','R','N','N','R','N','R','R']
for th in [0.3,0.5,0.7]:
    tp=sum(s>=th and l=='R' for s,l in zip(sc,tl)); fp=sum(s>=th and l=='N' for s,l in zip(sc,tl))
    fn=sum(s<th and l=='R' for s,l in zip(sc,tl)); tn=sum(s<th and l=='N' for s,l in zip(sc,tl))
    P=tp/(tp+fp) if tp+fp else float('nan'); R=tp/(tp+fn)
    cost=fn*100+fp*10
    print("th",th,"TP FP FN TN",tp,fp,fn,tn,"acc",(tp+tn)/10,"P",round(P,4),"R",R,"cost(FN100,FP10)",cost)
print("==== misc")
rh_all=[70,78,85,90,65,88,92,87,72,89,80]; print("mean11",round(sum(rh_all)/11,4))
rh_tr=[70,78,85,90,65,88,92]; print("mean train7",round(sum(rh_tr)/7,4))
print("mean with 0 fill (12 values)", round((sum(rh_all)+0)/12,4))
print("daily total", 0.0+4.5+2.0)
print("threshold family t=0.5 vs 2.5 train err recomputed above: 1 vs 2")
print("x4 abs err", abs(4.5-2.0), "row8 abs err", abs(0.3-0.0))
print("paper avg F1 mean of four", round((0.69+0.59+0.73+0.63)/4,4))
print("RH 900 typo mean distortion", round((sum(rh_all)-80+900)/11,4))

# =====================================================================
# v1.1 additions (2026-11-29) — every new or changed number in chapter.md
# Each value is asserted; the script must finish with "ALL v1.1 CHECKS PASSED".
# =====================================================================
def close(a, b, tol=5e-4):
    assert abs(a - b) <= tol, (a, b)

print("==== v1.1 EX-2.2.3 median and outlier")
rh11 = [70,78,85,90,65,88,92,87,72,89,80]
assert st.median(rh11) == 85
rh_typo = [v if v != 80 else 900 for v in rh11]
assert st.median(rh_typo) == 87
close(sum(rh_typo)/11, 156.0)
yv = [r[3] for r in D]
close(sum(yv), 13.4); close(sum(yv)/12, 1.1167)
assert st.median(yv) == 0.15
close((sum(yv)+45)/13, 4.4923)
assert st.median(yv+[45]) == 0.3
print("median RH 11 =85; with typo 900 =87 (mean 156.0); y mean 1.117 median 0.15; +45mm: mean 4.492 median 0.3")

print("==== v1.1 EX-2.4.4 (a) 5-fold CV on D-RAIN-12 rows 1-10")
grid = [0.5,1.0,1.5,2.0,2.5]
rows = D[:10]
foldB, foldA, folds_no_rain = [], [], []
for k in range(5):
    va = rows[2*k:2*k+2]; trn = rows[:2*k] + rows[2*k+2:]
    errs = {t: sum((('R' if r[1] >= t else 'N') != lab(r[3])) for r in trn) for t in grid}
    best = min(errs.values()); tstar = min(t for t in grid if errs[t] == best)  # tie -> smallest t
    assert tstar == 0.5
    foldB.append(sum((('R' if r[1] >= tstar else 'N') != lab(r[3])) for r in va) / 2)
    foldA.append(sum(lab(r[3]) != 'N' for r in va) / 2)
    if all(lab(r[3]) == 'N' for r in va): folds_no_rain.append(k+1)
assert foldB == [0, 0, 0.5, 0, 0] and foldA == [0, 1, 0, 1, 0.5]
close(sum(foldB)/5, 0.10); close(sum(foldA)/5, 0.50)
assert folds_no_rain == [1, 3]
print("B fold error rates", foldB, "mean 0.10; A", foldA, "mean 0.50; folds without rain", folds_no_rain)

print("==== v1.1 EX-2.4.4 (b) D-RARE-20 consecutive vs stratified 4-fold")
rain_days = [15, 17, 18, 20]
cons = [sum(1 for d in rain_days if 5*k < d <= 5*k+5) for k in range(4)]
assert cons == [0, 0, 1, 3]
assert [4 - c for c in cons] == [4, 4, 3, 1]   # rain days left for training per fold
close(4/20, 0.20); close(3/15, 0.20)          # stratified: each fold 1 rain + 4 dry; train 3 of 15
print("consecutive rain per fold", cons, "train rain", [4-c for c in cons], "; stratified 1 per fold, train 3/15 = 0.20")

print("==== v1.1 EX-2.5.2 error rate and one-day swing of recall")
TP,FN,FP,TN = 5,2,4,89
close((FP+FN)/100, 0.06); close(1 - (TP+TN)/100, 0.06); close(7/100, 0.07)
close(1/7, 0.1429); close(4/7, 0.5714); close(6/7, 0.8571)
print("error rate model 0.06 baseline 0.07; recall step 1/7 = 0.143 (4/7=0.571, 6/7=0.857)")

print("==== v1.1 EX-2.5.5 specificity, balanced accuracy, prevalence")
def rates(TP, FN, FP, TN):
    n = TP+FN+FP+TN
    return dict(prev=(TP+FN)/n, acc=(TP+TN)/n, P=TP/(TP+FP) if TP+FP else float('nan'),
                R=TP/(TP+FN), spec=TN/(TN+FP), fpr=FP/(FP+TN), ba=(TP/(TP+FN) + TN/(TN+FP))/2)
m = rates(5, 2, 4, 89); b = rates(0, 7, 0, 93)
close(m['spec'], 0.9570); close(m['fpr'], 0.0430); close(m['ba'], 0.8356); close(b['ba'], 0.5)
close(m['prev'], 0.07)
wet = rates(50, 20, 4, 89); dry = rates(5, 2, 40, 890)
close(wet['prev'], 0.4294); close(wet['acc'], 0.8528); close(wet['P'], 0.9259); close(wet['R'], 0.7143); close(wet['spec'], 0.9570); close(wet['ba'], 0.8356)
close(dry['prev'], 0.0075); close(dry['acc'], 0.9552); close(dry['P'], 0.1111); close(dry['R'], 0.7143); close(dry['spec'], 0.9570); close(dry['ba'], 0.8356)
for nm, r in [("D-TEST-100", m), ("baseline", b), ("wet 70:93", wet), ("dry 7:930", dry)]:
    print(nm, {k: round(v, 4) for k, v in r.items()})

print("==== v1.1 EX-2.6.3 PR and ROC curves on EX-2.6.1 scores")
sc = [0.0,0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9]
tl = ['N','N','N','R','N','N','R','N','R','R']
def curve(sc, tl):
    P = tl.count('R'); N = tl.count('N'); pts = []
    for th in sorted(set(sc), reverse=True):
        tp = sum(s >= th and l == 'R' for s, l in zip(sc, tl)); fp = sum(s >= th and l == 'N' for s, l in zip(sc, tl))
        pts.append((th, tp, fp, tp/P, fp/N, tp/(tp+fp)))
    return pts, P, N
def auc_trap(pts):
    xs = [0.0] + [p[4] for p in pts]; ys = [0.0] + [p[3] for p in pts]
    return sum((xs[i]-xs[i-1])*(ys[i]+ys[i-1])/2 for i in range(1, len(xs)))
def auc_pairs(sc, tl):
    pos = [s for s, l in zip(sc, tl) if l == 'R']; neg = [s for s, l in zip(sc, tl) if l == 'N']
    w = sum(1.0 if p > q else 0.5 if p == q else 0.0 for p in pos for q in neg)
    return w, len(pos)*len(neg)
def ap(pts):
    prevR = 0.0; s = 0.0
    for th, tp, fp, R, F, Pr in pts:
        s += (R - prevR) * Pr; prevR = R
    return s
pts, Pn, Nn = curve(sc, tl)
for p in pts: print("th %.1f TP %d FP %d TPR %.3f FPR %.3f P %.3f" % p)
w, tot = auc_pairs(sc, tl); assert (w, tot) == (20, 24)
close(auc_trap(pts), 0.8333); close(w/tot, 0.8333)
close(ap(pts), 0.8304); close(Pn/(Pn+Nn), 0.40)
th03 = [p for p in pts if p[0] == 0.3][0]; close(th03[4], 0.5); close(th03[3], 1.0)
th05 = [p for p in pts if p[0] == 0.5][0]; close(th05[4], 1/3); close(th05[3], 0.75)
th07 = [p for p in pts if p[0] == 0.7][0]; close(th07[4], 1/6); close(th07[3], 0.5)
# dry-season variant: every no-rain case repeated 10 times with the same score
sc10 = [s for s, l in zip(sc, tl) if l == 'R'] + [s for s, l in zip(sc, tl) if l == 'N' for _ in range(10)]
tl10 = ['R']*4 + ['N']*60
pts10, P10, N10 = curve(sc10, tl10)
w10, tot10 = auc_pairs(sc10, tl10); assert (w10, tot10) == (200, 240)
close(auc_trap(pts10), 0.8333); close(ap(pts10), 0.5871); close(P10/(P10+N10), 0.0625)
p05 = [p for p in pts10 if p[0] == 0.5][0]; assert (p05[1], p05[2]) == (3, 20); close(p05[5], 0.1304); close(p05[4], 1/3)
print("AUC 0.833 (20/24 pairs) both; AP 0.830 -> 0.587; PR baseline 0.40 -> 0.0625; precision@0.5 0.60 -> 0.130")

print("==== v1.1 misc arithmetic in prose")
close(2*100*20/120, 33.3333); close(1/8, 0.125); close(40/45, 0.8889); close(40/930, 0.0430)
close(0.5*(1/6) + 0.75*(2/6) + 1.0*(3/6), 0.8333); close(3/5, 0.60); close(20/60, 0.3333)
close(0.25*1 + 0.25*1 + 0.25*0.75 + 0.25*(4/7), 0.8304)
print("harmonic 100/20 -> 33.33; 1/8 = 0.125; dry-season false-alarm share 40/45 = 0.889; step-area AUC 0.833")
print("v1.1 main checks passed")

print("==== v1.1 end-of-chapter Q6 (answer key)")
q = rates(15, 5, 10, 170)
close(q['acc'], 0.925); close(1-q['acc'], 0.075); close(q['P'], 0.60); close(q['R'], 0.75)
close(2*0.6*0.75/1.35, 0.6667); close(q['spec'], 0.9444); close(q['ba'], 0.8472)
qb = rates(0, 20, 0, 180); close(qb['acc'], 0.90); close(qb['ba'], 0.5)
print("Q6 model acc .925 err .075 P .60 R .75 F1 .667 spec .944 BA .847; baseline acc .90 BA .5")
print("ALL v1.1 CHECKS PASSED")

# Appendix-style tables: retention of denominators, residuals and decision costs.
for counts, expected in (
    ((5, 2, 4, 89), (94, 100, 5, 7, 5, 9, 10, 16)),
    ((6, 1, 4, 89), (95, 100, 6, 7, 6, 10, 12, 17)),
    ((0, 7, 0, 93), (93, 100, 0, 7, 0, 0, 0, 7)),
):
    true_positive, false_negative, false_positive, true_negative = counts
    fractions = (
        true_positive + true_negative, sum(counts),
        true_positive, true_positive + false_negative,
        true_positive, true_positive + false_positive,
        2 * true_positive, 2 * true_positive + false_positive + false_negative,
    )
    assert fractions == expected
close(100 / 7, 14.3, tol=0.05)

actual_rain = [0.0, 0.5, 1.0, 3.0, 6.0]
for prediction, squares, final_error in (
    ([0.6, 1.1, 1.6, 2.4, 5.4], 1.8, 0.6),
    ([0.0, 0.5, 1.0, 3.0, 3.0], 9.0, 3.0),
):
    residuals = [actual - predicted for actual, predicted in zip(actual_rain, prediction)]
    close(sum(map(abs, residuals)), 3.0)
    close(sum(error ** 2 for error in residuals), squares)
    close(residuals[-1], final_error)

for cost_fn, expected_costs in ((100, [30, 120, 210]), (10, [30, 30, 30]), (5, [30, 25, 20])):
    costs = [
        (Pn - true_positive) * cost_fn + false_positive * 10
        for threshold, true_positive, false_positive, *_ in (th03, th05, th07)
    ]
    assert costs == expected_costs
print("Appendix-style metric, residual and decision tables verified.")
