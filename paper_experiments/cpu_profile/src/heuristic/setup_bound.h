#ifndef SETUP_BOUND_H
#define SETUP_BOUND_H

#include <vector>

struct PathState;

// SS-ONLY bound on setupTNS via useful-skew scheduling (the FF corner is irrelevant to setup).
//
// Relax every FF's clock arrival a_i to be FREE. For a setup path launch u -> capture v with data
// delay dataSS_p:
//     setupSlack_p = (T - 0.08*T - dataSS_p) + (a_v - a_u)        (a_v - a_u = the clock skew)
// The best achievable setupTNS = max over {a_i} of sum_p min(0, setupSlack_p). That objective is
// concave + piecewise-linear, so coordinate ascent on a_i (each step the exact 1D optimum) reaches
// the global maximum.
//
// The returned value (<= 0) is an OPTIMISTIC ceiling on setupTNS == a LOWER bound on the
// unavoidable |violation|: relaxing the arrivals can only help, so the real clock tree (which
// shares subtrees, can only ADD buffer delay, pays area, and must also keep hold) cannot do better.
// For a design with no positive constraint cycle it returns 0 (skew alone can clear setup).
double setupTNSSkewBound(const std::vector<PathState>& paths, double periodSS);

#endif
