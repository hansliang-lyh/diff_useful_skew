#ifndef VALIDATE_H
#define VALIDATE_H

#include <string>
#include <vector>

#include "clock_tree.h"
#include "liberty.h"

// Collect the name of every cell stored in tree.cells (insertion order).
std::vector<std::string> collectCellNames(const ClockTree& tree);

// Legality validator for an optimized clock tree.
//
// `originalCellNames` is the set of cell names that existed before optimization
// (e.g. captured with collectCellNames() on the input tree). The check enforces
// the contest rules:
//   (a) no original cell was deleted or renamed,
//   (b) all cell names are unique,
//   (c) inserted buffers are named NEW_BUF_0 .. NEW_BUF_{m-1} (sequential),
//   (d) every buffer's type resolves in the library and 1 <= fanout <= maxFanout,
//   (e) every non-root cell has a consistent single driver (parent back-link),
//   (f) every DFF is a leaf (no children),
//   (g) the root is present and is a Root cell.
//
// Returns true iff every rule holds. On the first violation it fills `reason`
// with a human-readable message naming the offending cell and rule, and returns
// false.
bool validateLegalClockTree(const ClockTree& tree, const Liberty& lib,
                            const std::vector<std::string>& originalCellNames,
                            std::string& reason);

#endif
