"""Benchmark tables for bresc-lab.  Run: python3 -m benchmarks.bench

All numbers exact (Fraction); printed as decimals for readability.
"""
import random
from fractions import Fraction as F

from bresc.core import (
    Target, chain_target, flip,
    gibbs_random_scan, gibbs_systematic, parallel_gibbs, subset_parallel,
    remask_kernel, parallel_remask, mixture, compose,
    rho_constant, rho_naive_confidence, rho_naive_token, rho_balanced,
    rho_scaled_confidence, rho_mixed, uncertainty, noisy_conditional,
    stationary, stationary_tv, db_residual, tv_curve, expected_remasks,
)


def rho_antibalanced(c):
    c = F(c)
    return lambda t, i, x: c / (uncertainty(t, i, x) + c)


def d(v):
    return f"{float(v):.4f}"


def table1():
    print("== 1. Stationary TV / DB residual vs coupling (chain n=3) ==")
    kernels = [
        ("gibbs random scan", lambda t: gibbs_random_scan(t)),
        ("gibbs systematic", lambda t: gibbs_systematic(t)),
        ("parallel gibbs", lambda t: parallel_gibbs(t)),
        ("remask naive confidence", lambda t: remask_kernel(t, rho_naive_confidence)),
        ("remask naive token 1/4,3/4", lambda t: remask_kernel(t, rho_naive_token(F(1, 4), F(3, 4)))),
        ("remask balanced c=1/4", lambda t: remask_kernel(t, rho_balanced(F(1, 4)))),
        ("parallel remask balanced", lambda t: parallel_remask(t, rho_balanced(F(1, 4)))),
        ("parallel remask naive", lambda t: parallel_remask(t, rho_naive_confidence)),
    ]
    for J in [F(1), F(2), F(4), F(9)]:
        t = chain_target(3, J)
        print(f"-- J={J}")
        for name, mk in kernels:
            P = mk(t)
            print(f"   {name:28s} statTV={d(stationary_tv(t, P))}  DBres={d(db_residual(t, P))}")


def table2():
    print("\n== 2. Drift: scaling rho does not help; balanced part dilutes ==")
    t = chain_target(3, F(4))
    for b in [F(1, 8), F(1, 4), F(1, 2), F(1)]:
        P = remask_kernel(t, rho_scaled_confidence(b))
        print(f"   rho={b}*(1-conf)  statTV={d(stationary_tv(t, P))}  DBres={d(db_residual(t, P))}")
    for b in [F(0), F(1, 8), F(1, 4), F(1, 2)]:
        P = remask_kernel(t, rho_mixed(F(1, 2), b))
        print(f"   rho=1/2+{b}*(1-conf)  statTV={d(stationary_tv(t, P))}")


def table3():
    print("\n== 3. Drift without coupling (independent skewed n=3) + n=1 odds ==")
    t = Target([(F(1), F(3)), (F(1), F(1)), (F(2), F(1))], {})
    for name, P in [("parallel gibbs", parallel_gibbs(t)),
                    ("remask naive confidence", remask_kernel(t, rho_naive_confidence)),
                    ("parallel remask naive", parallel_remask(t, rho_naive_confidence)),
                    ("remask balanced", remask_kernel(t, rho_balanced(F(1, 4))))]:
        print(f"   {name:28s} statTV={d(stationary_tv(t, P))}")
    t1 = Target([(F(1), F(3))], {})
    pi = stationary(remask_kernel(t1, rho_naive_token(F(1, 4), F(3, 4))))
    print(f"   n=1 target odds 3, stationary odds {pi[1] / pi[0]} "
          f"(= rho(0)p(1)/(rho(1)p(0)))")


def table4():
    print("\n== 4. Staleness suppression: bias ~ q, not q^2 (chain n=3 J=4) ==")
    t = chain_target(3, F(4))
    for q in [F(1), F(1, 2), F(1, 4), F(1, 8), F(1, 16)]:
        tvv = stationary_tv(t, parallel_remask(t, rho_constant(q)))
        print(f"   parallel remask q={q}  statTV={d(tvv)}  TV/q={d(tvv / q)}")
    for lam in [F(1), F(1, 2), F(1, 4), F(1, 10)]:
        P = mixture([(lam, parallel_gibbs(t)),
                     (F(1) - lam, gibbs_random_scan(t))])
        print(f"   mixture lam={lam} parallel  statTV={d(stationary_tv(t, P))}")


def table5():
    print("\n== 5. Which coordinates update together matters (chain n=4 J=4) ==")
    t = chain_target(4, F(4))
    print(f"   subset {{0,2}} DBres={d(db_residual(t, subset_parallel(t, [0, 2])))}"
          f"   subset {{0,1}} DBres={d(db_residual(t, subset_parallel(t, [0, 1])))}")
    P = mixture([(F(1, 2), subset_parallel(t, [0, 2])),
                 (F(1, 2), subset_parallel(t, [1, 3]))])
    print(f"   random colour class (2 updates/step)  statTV={d(stationary_tv(t, P))}")
    print(f"   independent q=1/2 (E[updates]=2)      statTV="
          f"{d(stationary_tv(t, parallel_remask(t, rho_constant(F(1, 2)))))}")
    block = compose(subset_parallel(t, [0, 2]), subset_parallel(t, [1, 3]))
    curve = tv_curve(t, block, t.product_of_marginals(), 3)
    print(f"   2-colour block sweep TV: {[d(v) for v in curve]}"
          f"   parallel plateau {d(stationary_tv(t, parallel_gibbs(t)))}")


def table6():
    print("\n== 6. Finite horizon from product-of-marginals init (chain n=3 J=4) ==")
    t = chain_target(3, F(4))
    d0 = t.product_of_marginals()
    for name, P in [("gibbs random scan", gibbs_random_scan(t)),
                    ("parallel gibbs", parallel_gibbs(t)),
                    ("remask naive confidence", remask_kernel(t, rho_naive_confidence)),
                    ("remask balanced", remask_kernel(t, rho_balanced(F(1, 4)))),
                    ("parallel remask balanced", parallel_remask(t, rho_balanced(F(1, 4))))]:
        curve = tv_curve(t, P, d0, 12)
        print(f"   {name:28s} " + " ".join(d(v) for v in curve))
    print("   naive optimal stopping vs J:")
    for J in [F(2), F(4), F(9), F(16)]:
        tt = chain_target(3, J)
        P = remask_kernel(tt, rho_naive_confidence)
        curve = tv_curve(tt, P, tt.product_of_marginals(), 40)
        k = min(range(len(curve)), key=lambda i: curve[i])
        print(f"   J={J}: min TV {d(curve[k])} at step {k}, "
              f"plateau {d(stationary_tv(tt, P))}, init {d(curve[0])}")


def table7():
    print("\n== 7. Allocation direction flips between sequential and parallel ==")
    t = chain_target(3, F(4))
    d0 = t.product_of_marginals()
    rows = [("balanced c=1/8", rho_balanced(F(1, 8))),
            ("constant 2/3", rho_constant(F(2, 3))),
            ("anti-balanced c=1/2", rho_antibalanced(F(1, 2)))]
    for name, rho in rows:
        seq = tv_curve(t, remask_kernel(t, rho), d0, 10)[10]
        par = stationary_tv(t, parallel_remask(t, rho))
        print(f"   {name:22s} E[remasks/round]={d(expected_remasks(t, rho))} "
              f"seq TV@10={d(seq)}  parallel statTV={d(par)}")


def table8():
    print("\n== 8. Model error: naive drift can cancel denoiser bias ==")
    t = chain_target(3, F(4))
    for eps in [F(0), F(1, 10), F(1, 4), F(1, 3), F(2, 5), F(1, 2), F(3, 4)]:
        cond = noisy_conditional(t, eps)
        print(f"   eps={eps}  gibbs={d(stationary_tv(t, gibbs_random_scan(t, cond)))}"
              f"  balanced={d(stationary_tv(t, remask_kernel(t, rho_balanced(F(1, 4)), cond)))}"
              f"  naive={d(stationary_tv(t, remask_kernel(t, rho_naive_confidence, cond)))}"
              f"  parallel={d(stationary_tv(t, parallel_gibbs(t, cond)))}")


def table9():
    print("\n== 9. Census: 120 random rational targets n=3 ==")
    rng = random.Random(11)
    par_gt = naive_gt = bp_par = bp_naive = 0
    max_par = max_naive = F(0)
    for _ in range(120):
        h = [(F(1), F(rng.randint(1, 6), rng.randint(1, 6))) for _ in range(3)]
        J = {(0, 1): F(rng.randint(1, 8), rng.randint(1, 4)),
             (1, 2): F(rng.randint(1, 8), rng.randint(1, 4)),
             (0, 2): F(rng.randint(1, 4), rng.randint(1, 4))}
        t = Target(h, J)
        tv_par = stationary_tv(t, parallel_gibbs(t))
        tv_naive = stationary_tv(t, remask_kernel(t, rho_naive_confidence))
        tv_bp = stationary_tv(t, parallel_remask(t, rho_balanced(F(1, 4))))
        par_gt += tv_par > tv_naive
        naive_gt += tv_naive > tv_par
        bp_par += tv_bp < tv_par
        bp_naive += tv_bp < tv_naive
        max_par = max(max_par, tv_par)
        max_naive = max(max_naive, tv_naive)
    print(f"   parallel worse than naive: {par_gt}/120; naive worse: {naive_gt}/120")
    print(f"   balanced-parallel beats parallel {bp_par}/120, beats naive {bp_naive}/120")
    print(f"   max statTV: parallel {d(max_par)}, naive {d(max_naive)}")


def table10():
    print("\n== 10. DB iff rho context-only (census) + symmetry artifact ==")
    rng = random.Random(7)
    t = chain_target(2, F(3), [F(2), F(1, 2)])
    viol = 0
    for _ in range(300):
        table = {(i, x): F(rng.randint(0, 8), 8)
                 for i in range(2) for x in t.states}
        rho = lambda tt, i, x, table=table: table[(i, x)]
        context_only = all(table[(i, x)] == table[(i, flip(x, i, 1 - x[i]))]
                           for i in range(2) for x in t.states)
        viol += (db_residual(t, remask_kernel(t, rho)) == 0) != context_only
    print(f"   300 random rho tables: equivalence violations = {viol}")
    ts = chain_target(3, F(4))
    print(f"   symmetric chain: systematic TV after 2 sweeps = "
          f"{tv_curve(ts, gibbs_systematic(ts), ts.product_of_marginals(), 2)[2]}")
    tk = chain_target(3, F(4), [F(3), F(1, 2), F(2)])
    print(f"   skewed chain:    systematic TV after 2 sweeps = "
          f"{d(tv_curve(tk, gibbs_systematic(tk), tk.product_of_marginals(), 2)[2])}")


if __name__ == "__main__":
    for fn in [table1, table2, table3, table4, table5,
               table6, table7, table8, table9, table10]:
        fn()
