// Cost-aware Pinned-Base search. Python owns normalization and slot assignment.
#include <pybind11/numpy.h>
#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

namespace py = pybind11;
template <typename T>
using Array = py::array_t<T, py::array::c_style>;

struct Share {
    double added, relief, removed, burden;
};

// All mutable arrays are scratch space private to one layer of one plan.
static int search(Array<double> weights, Array<bool> original, Array<bool> placement,
                  Array<int64_t> counts, Array<double> loads,
                  int capacity, int budget, double penalty, double tolerance) {
    auto w = weights.unchecked<1>();
    auto origin = original.unchecked<2>();
    auto holds = placement.mutable_unchecked<2>();
    auto count = counts.mutable_unchecked<1>();
    auto load = loads.mutable_unchecked<1>();
    const int ranks = load.shape(0), empty = w.shape(0) - 1;
    if (ranks <= 0 || empty < ranks || empty % ranks || count.shape(0) != w.shape(0) ||
        holds.shape(0) != ranks || holds.shape(1) != w.shape(0) ||
        origin.shape(0) != ranks || origin.shape(1) != w.shape(0) ||
        capacity < 0 || budget < 0)
        throw py::value_error("inconsistent planner scratch arrays");

    py::gil_scoped_release release;
    const int epr = empty / ranks;
    std::vector<Share> share(empty + 1);
    std::vector<int> outgoing, incoming;
    std::vector<double> trial(ranks), best_load(ranks);
    int copies = 0;
    for (int64_t step = 0; step < int64_t(ranks) * capacity; ++step) {
        const int hot = std::max_element(load.data(0), load.data(0) + ranks) - load.data(0);
        const double peak = load(hot);
        std::pair<double, int> best{peak + penalty * copies - tolerance, copies};
        int dst = -1, remove = empty, add = empty;

        // The last index represents an empty slot and has zero deltas.
        for (int e = 0; e < empty; ++e) {
            const double n = count(e);
            double a = w(e) / (n + 1), b = w(e) / std::max(1., n - 1);
            share[e] = {a, a / n, b, b / n};
        }
        for (int r = 0; r < ranks; ++r) {
            outgoing.clear();
            incoming.clear();
            for (int e = 0; e < empty; ++e) {
                if (holds(r, e)) {
                    if (e / epr != r) outgoing.push_back(e);  // never evict a base
                } else if (w(e) > 0 && (r == hot || holds(hot, e))) {
                    incoming.push_back(e);
                }
            }
            if (r == hot) incoming.push_back(empty);  // dropping a replica can help
            else if (int(outgoing.size()) < capacity) outgoing.push_back(empty);

            // Rank, old expert, then new expert is the stable tie order.
            for (int old : outgoing) for (int next : incoming) {
                int writes = copies + int(next != empty && !origin(r, next))
                                    - int(old != empty && !origin(r, old));
                if (writes > budget) continue;
                const Share &a = share[next], &b = share[old];
                const double cost = penalty * writes;
                // Reject using just the destination and bottleneck before
                // evaluating the other ranks. Preserve NumPy's operation order.
                trial[r] = load(r) + a.added + (b.burden - b.removed);
                double high = trial[r];
                if (r != hot)
                    high = std::max(high, load(hot) - a.relief +
                                         (holds(hot, old) ? b.burden : 0.));
                if (high >= peak - tolerance || high + cost > best.first) continue;
                for (int h = 0; h < ranks; ++h) {
                    if (h == r) continue;
                    trial[h] = load(h) - (holds(h, next) ? a.relief : 0.)
                                       + (holds(h, old) ? b.burden : 0.);
                    high = std::max(high, trial[h]);
                }
                std::pair<double, int> key{high + cost, writes};
                if (high < peak - tolerance && key < best) {
                    best = key;
                    dst = r;
                    remove = old;
                    add = next;
                    best_load = trial;
                }
            }
        }
        if (dst < 0) break;
        if (remove != empty) { holds(dst, remove) = false; --count(remove); }
        if (add != empty) { holds(dst, add) = true; ++count(add); }
        std::copy(best_load.begin(), best_load.end(), load.mutable_data(0));
        copies = best.second;
    }
    return copies;
}

PYBIND11_MODULE(replicapace_planner, m) {
    m.def("search", &search);
}
