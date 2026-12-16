#include "clock_tree.h"

#include <algorithm>
#include <string>
#include <unordered_set>

// --- Tree-mutation primitives: BranchMerging (insert a group buffer / merge a branch),
//     BufferRemoval (delete a buffer + reparent its children), SeriesInsert (an n>1 chain). ---

// BranchMerging: insert a new buffer of `cellType` between `source` and `sinks` (which must be
// children of source) -- source drives the new buffer, the buffer drives the sinks. This is the
// group-buffer / branch-merge primitive; materializeGroups uses it to realize a learned group.
Buffer* ClockTree::BranchMerging(Cell* source, std::vector<Cell*>& sinks, const CellType* cellType) {
    if (source == nullptr || sinks.empty() || cellType == nullptr) return nullptr;
    for (Cell* sink : sinks)
        if (sink == nullptr || sink->parent != source) return nullptr;   // sinks must be source's children

    Buffer* newBuf = addBuffer("NEW_BUF_" + std::to_string(nextNewBuf++), cellType->name);

    auto& srcChildren = source->children;
    size_t insertPos = srcChildren.size();                        // place the buffer at the 1st sink
    for (size_t i = 0; i < srcChildren.size() && insertPos == srcChildren.size(); i++)
        for (Cell* sink : sinks)
            if (srcChildren[i] == sink) { insertPos = i; break; }

    for (Cell* sink : sinks) {
        srcChildren.erase(std::find(srcChildren.begin(), srcChildren.end(), sink));
        sink->parent = nullptr;
    }
    srcChildren.insert(srcChildren.begin() + insertPos, newBuf);
    newBuf->parent = source;
    source->fanout = static_cast<int>(srcChildren.size());
    for (Cell* sink : sinks) newBuf->addChild(sink);             // re-parent the sinks onto the buffer
    return newBuf;
}

// BufferRemoval: delete a buffer, splicing its children into the parent's child list at the
// buffer's position (preserving order). Used by projectToLegalTree for the n<0.5 deletions.
void ClockTree::BufferRemoval(Cell* buffer) {
    if (buffer == nullptr || !buffer->isBuffer() || buffer->parent == nullptr) return;

    Cell* parent = buffer->parent;
    std::vector<Cell*> children = buffer->children;
    auto& siblings = parent->children;
    auto pos = std::find(siblings.begin(), siblings.end(), buffer);
    if (pos == siblings.end()) return;

    size_t insertIndex = static_cast<size_t>(pos - siblings.begin());
    siblings.erase(pos);
    for (Cell* child : children) child->parent = parent;
    siblings.insert(siblings.begin() + insertIndex, children.begin(), children.end());
    parent->fanout = static_cast<int>(siblings.size());

    buffer->children.clear();
    buffer->parent = nullptr;
    buffer->fanout = 0;
    nameToCell.erase(buffer->name);
    nameToType.erase(buffer->name);
    cells.erase(std::remove_if(cells.begin(), cells.end(),
                    [buffer](const std::unique_ptr<Cell>& c) { return c.get() == buffer; }),
                cells.end());
}

// Materialize a series chain of `extra` new buffers on the single edge feeding `cell`:
//   parent -> NEW_BUF -> ... -> NEW_BUF -> cell  (extra new buffers, each fanout 1).
// Realizes a continuous buffer count n>1 as discrete series buffers. No-op for root / extra<=0.
void ClockTree::SeriesInsert(Cell* cell, int extra, const std::string& type) {
    if (extra <= 0 || cell == nullptr || cell->parent == nullptr) return;

    Cell* parent = cell->parent;
    auto& pch = parent->children;
    auto pos = std::find(pch.begin(), pch.end(), cell);
    if (pos == pch.end()) return;
    pch.erase(pos);                 // detach cell from its parent
    parent->fanout = static_cast<int>(pch.size());   // addChild below counts the new link

    Cell* prev = parent;            // rebuild parent -> nb_1 -> ... -> nb_extra -> cell
    for (int i = 0; i < extra; i++) {
        Buffer* nb = addBuffer("NEW_BUF_" + std::to_string(nextNewBuf++), type);
        prev->addChild(nb);
        prev = nb;
    }
    prev->addChild(cell);
}

bool ClockTree::MergeChainPrefixes(Cell* parent, const std::vector<Cell*>& roots,
                                   int sharedDepth, const std::vector<std::string>& types) {
    if (parent == nullptr || roots.size() < 2 || sharedDepth < 1
        || static_cast<int>(types.size()) != sharedDepth || liberty == nullptr)
        return false;

    std::unordered_set<Cell*> rootSet, removed;
    std::vector<Cell*> payloads;
    size_t insertPos = parent->children.size();
    for (Cell* root : roots) {
        if (root == nullptr || root->parent != parent || !rootSet.insert(root).second)
            return false;
        auto pos = std::find(parent->children.begin(), parent->children.end(), root);
        if (pos == parent->children.end()) return false;
        insertPos = std::min(insertPos, static_cast<size_t>(pos - parent->children.begin()));
        Cell* current = root;
        for (int level = 0; level < sharedDepth; level++) {
            if (current == nullptr || !current->isBuffer()
                || current->name.rfind("NEW_BUF", 0) != 0
                || current->children.size() != 1 || !removed.insert(current).second)
                return false;
            current = current->children[0];
        }
        payloads.push_back(current);
    }
    std::unordered_set<Cell*> payloadSet;
    for (Cell* payload : payloads)
        if (payload == nullptr || removed.count(payload) || !payloadSet.insert(payload).second)
            return false;
    for (int level = 0; level < sharedDepth; level++) {
        const CellType* type = liberty->findCellType(types[level]);
        int fanout = level + 1 == sharedDepth ? static_cast<int>(payloads.size()) : 1;
        if (type == nullptr || type->maxFanout() < fanout) return false;
    }

    auto& siblings = parent->children;
    siblings.erase(std::remove_if(siblings.begin(), siblings.end(),
                    [&](Cell* child) { return rootSet.count(child) != 0; }), siblings.end());
    insertPos = std::min(insertPos, siblings.size());
    for (Cell* payload : payloads) payload->parent = nullptr;
    for (Cell* cell : removed) {
        nameToCell.erase(cell->name);
        nameToType.erase(cell->name);
    }
    cells.erase(std::remove_if(cells.begin(), cells.end(),
                    [&](const std::unique_ptr<Cell>& cell) {
                        return removed.count(cell.get()) != 0;
                    }), cells.end());

    Cell* first = nullptr;
    Cell* previous = nullptr;
    for (const std::string& type : types) {
        Buffer* buffer = addBuffer("NEW_BUF_" + std::to_string(nextNewBuf++), type);
        if (first == nullptr) first = buffer;
        if (previous != nullptr) previous->addChild(buffer);
        previous = buffer;
    }
    siblings.insert(siblings.begin() + insertPos, first);
    first->parent = parent;
    parent->fanout = static_cast<int>(siblings.size());
    for (Cell* payload : payloads) previous->addChild(payload);
    return true;
}
