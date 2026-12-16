#include "setup_bound.h"

#include <algorithm>
#include <cmath>
#include <unordered_map>

#include "timing_node.h"   // NodeState
#include "timing_path.h"   // PathState

double setupTNSSkewBound(const std::vector<PathState>& paths, double periodSS)
{
    double slackConst = periodSS - 0.08 * periodSS;   // T - setup guard; c_p = slackConst - dataSS_p

    // Index the FFs that appear as a launch/capture endpoint; a[i] = that FF's free clock arrival.
    std::unordered_map<NodeState*, int> id;
    auto idx = [&](NodeState* n) {
        auto it = id.find(n);
        if (it != id.end()) return it->second;
        int k = static_cast<int>(id.size());
        id[n] = k;
        return k;
    };
    struct Edge { int cap, launch; double c; };          // setupSlack = c + a[cap] - a[launch]
    std::vector<Edge> edges;
    edges.reserve(paths.size());
    for (const PathState& p : paths)
        if (p.launch && p.capture)
            edges.push_back({idx(p.capture), idx(p.launch), slackConst - p.dataSS});

    int N = static_cast<int>(id.size());
    if (N == 0 || edges.empty()) return 0.0;

    std::vector<double> a(N, 0.0);
    std::vector<std::vector<int>> asCap(N), asLaunch(N);
    for (int e = 0; e < static_cast<int>(edges.size()); e++)
    {
        asCap[edges[e].cap].push_back(e);
        asLaunch[edges[e].launch].push_back(e);
    }
    auto slack = [&](const Edge& e) { return e.c + a[e.cap] - a[e.launch]; };

    // Coordinate ascent: set each a[i] to the breakpoint maximizing the (concave, piecewise-linear)
    // local objective. The optimum of a piecewise-linear concave function is at a breakpoint (a path
    // slack crossing 0): a[i] = a[launch] - c (cap paths) or a[i] = a[cap] + c (launch paths).
    for (int iter = 0; iter < 100; iter++)
    {
        bool moved = false;
        for (int i = 0; i < N; i++)
        {
            if (asCap[i].empty() && asLaunch[i].empty()) continue;
            auto localObj = [&](double ai) {
                double save = a[i], s = 0.0;
                a[i] = ai;
                for (int e : asCap[i])    s += std::min(0.0, slack(edges[e]));
                for (int e : asLaunch[i]) s += std::min(0.0, slack(edges[e]));
                a[i] = save;
                return s;
            };
            double bestA = a[i], bestObj = localObj(a[i]);
            for (int e : asCap[i])
            {
                double bp = a[edges[e].launch] - edges[e].c, o = localObj(bp);
                if (o > bestObj) { bestObj = o; bestA = bp; }
            }
            for (int e : asLaunch[i])
            {
                double bp = a[edges[e].cap] + edges[e].c, o = localObj(bp);
                if (o > bestObj) { bestObj = o; bestA = bp; }
            }
            if (std::fabs(bestA - a[i]) > 1e-12) { a[i] = bestA; moved = true; }
        }
        if (!moved) break;
    }

    double tns = 0.0;
    for (const Edge& e : edges) tns += std::min(0.0, slack(e));
    return tns;
}
