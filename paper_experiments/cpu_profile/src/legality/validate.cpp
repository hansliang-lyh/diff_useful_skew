#include "validate.h"

#include <string>
#include <unordered_set>
#include <vector>

std::vector<std::string> collectCellNames(const ClockTree& tree)
{
    std::vector<std::string> names;
    names.reserve(tree.cells.size());
    for (size_t i = 0; i < tree.cells.size(); ++i)
    {
        Cell* cell = tree.cells[i].get();
        if (cell != nullptr)
        {
            names.push_back(cell->name);
        }
    }
    return names;
}

// True if every character of s is a decimal digit and s is non-empty.
static bool isAllDigits(const std::string& s)
{
    if (s.empty())
    {
        return false;
    }
    for (size_t i = 0; i < s.size(); ++i)
    {
        if (s[i] < '0' || s[i] > '9')
        {
            return false;
        }
    }
    return true;
}

bool validateLegalClockTree(const ClockTree& tree, const Liberty& lib,
                            const std::vector<std::string>& originalCellNames,
                            std::string& reason)
{
    const std::string newBufPrefix = "NEW_BUF";

    // (a) every original cell name still present (not deleted or renamed).
    for (size_t i = 0; i < originalCellNames.size(); ++i)
    {
        const std::string& name = originalCellNames[i];
        if (tree.nameToCell.find(name) == tree.nameToCell.end())
        {
            reason = "rule (a): original cell '" + name +
                     "' is missing (deleted or renamed)";
            return false;
        }
    }

    std::unordered_set<std::string> originalSet(originalCellNames.begin(),
                                                originalCellNames.end());

    // (b) all cell names in the tree are unique.
    std::unordered_set<std::string> seen;
    seen.reserve(tree.cells.size() * 2);
    for (size_t i = 0; i < tree.cells.size(); ++i)
    {
        Cell* cell = tree.cells[i].get();
        if (cell == nullptr)
        {
            continue;
        }
        if (!seen.insert(cell->name).second)
        {
            reason = "rule (b): duplicate cell name '" + cell->name + "'";
            return false;
        }
    }

    // (c) naming of inserted buffers: collect the integer suffix k of every
    // NEW_BUF_<k>, and require any non-NEW_BUF buffer to be original.
    std::vector<int> insertedIndices;
    for (size_t i = 0; i < tree.cells.size(); ++i)
    {
        Cell* cell = tree.cells[i].get();
        if (cell == nullptr || !cell->isBuffer())
        {
            continue;
        }

        const std::string& name = cell->name;
        bool hasNewPrefix =
            name.compare(0, newBufPrefix.size(), newBufPrefix) == 0;

        if (!hasNewPrefix)
        {
            // An existing (non-inserted) buffer must be in the original set.
            if (originalSet.find(name) == originalSet.end())
            {
                reason = "rule (c): buffer '" + name +
                         "' is not original and does not start with \"NEW_BUF\"";
                return false;
            }
            continue;
        }

        // Inserted buffer: must be exactly "NEW_BUF_<k>" with k a non-negative
        // integer. Find the suffix after the last '_'.
        std::string expectedHead = newBufPrefix + "_";
        bool wellFormed =
            name.compare(0, expectedHead.size(), expectedHead) == 0;
        if (wellFormed)
        {
            size_t underscore = name.rfind('_');
            std::string suffix = name.substr(underscore + 1);
            if (!isAllDigits(suffix))
            {
                wellFormed = false;
            }
            else
            {
                int k = -1;
                try
                {
                    k = std::stoi(suffix);
                }
                catch (...)
                {
                    wellFormed = false;
                }
                if (wellFormed && k >= 0)
                {
                    insertedIndices.push_back(k);
                }
                else
                {
                    wellFormed = false;
                }
            }
        }

        if (!wellFormed)
        {
            reason = "rule (c): inserted buffer '" + name +
                     "' is not named exactly NEW_BUF_<k> with k a "
                     "non-negative integer";
            return false;
        }
    }

    // (c) the set of suffixes must be exactly {0, 1, ..., m-1}.
    size_t m = insertedIndices.size();
    std::unordered_set<int> indexSet(insertedIndices.begin(),
                                     insertedIndices.end());
    if (indexSet.size() != m)
    {
        reason = "rule (c): inserted buffer indices contain duplicates";
        return false;
    }
    for (size_t k = 0; k < m; ++k)
    {
        if (indexSet.find(static_cast<int>(k)) == indexSet.end())
        {
            reason = "rule (c): inserted buffer indices are not sequential "
                     "from 0 (missing NEW_BUF_" + std::to_string(k) + ")";
            return false;
        }
    }

    // (d) every buffer has a valid library type and a legal fanout.
    for (size_t i = 0; i < tree.cells.size(); ++i)
    {
        Cell* cell = tree.cells[i].get();
        if (cell == nullptr || !cell->isBuffer())
        {
            continue;
        }
        Buffer* buf = static_cast<Buffer*>(cell);
        const CellType* ct = lib.findCellType(buf->type);
        if (ct == nullptr)
        {
            reason = "rule (d): buffer '" + buf->name + "' has type '" +
                     buf->type + "' which is not in the library";
            return false;
        }
        size_t fanout = buf->children.size();
        int maxFanout = ct->maxFanout();
        if (fanout < 1 || static_cast<int>(fanout) > maxFanout)
        {
            reason = "rule (d): buffer '" + buf->name + "' has fanout " +
                     std::to_string(fanout) + " outside [1, " +
                     std::to_string(maxFanout) + "]";
            return false;
        }
    }

    // (e) every non-root cell has a consistent single driver (parent back-link).
    for (size_t i = 0; i < tree.cells.size(); ++i)
    {
        Cell* cell = tree.cells[i].get();
        if (cell == nullptr || cell->isRoot())
        {
            continue;
        }
        Cell* parent = cell->parent;
        if (parent == nullptr)
        {
            reason = "rule (e): non-root cell '" + cell->name +
                     "' has no driver (null parent)";
            return false;
        }
        bool found = false;
        for (size_t j = 0; j < parent->children.size(); ++j)
        {
            if (parent->children[j] == cell)
            {
                found = true;
                break;
            }
        }
        if (!found)
        {
            reason = "rule (e): cell '" + cell->name +
                     "' is not in its parent '" + parent->name +
                     "' children list (inconsistent driver)";
            return false;
        }
    }

    // (f) every DFF is a leaf.
    for (size_t i = 0; i < tree.cells.size(); ++i)
    {
        Cell* cell = tree.cells[i].get();
        if (cell == nullptr || !cell->isDFF())
        {
            continue;
        }
        if (cell->children.size() != 0)
        {
            reason = "rule (f): DFF '" + cell->name + "' has " +
                     std::to_string(cell->children.size()) +
                     " children (must be a leaf)";
            return false;
        }
    }

    // (g) the root is present and is a Root cell.
    if (tree.root == nullptr)
    {
        reason = "rule (g): tree.root is null";
        return false;
    }
    if (!tree.root->isRoot())
    {
        reason = "rule (g): tree.root ('" + tree.root->name +
                 "') is not a Root cell";
        return false;
    }

    reason.clear();
    return true;
}
