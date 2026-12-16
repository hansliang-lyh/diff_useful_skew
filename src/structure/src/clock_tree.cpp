#include "clock_tree.h"

#include <stdexcept>
#include <utility>

Cell* ClockTree::findCell(const std::string& name) const {
    auto iter = nameToCell.find(name);
    if (iter == nameToCell.end()) {
        return nullptr;
    }
    return iter->second;
}

Cell* ClockTree::addRoot(std::string name) {
    rootName = name;
    auto cell = std::make_unique<Cell>(name, CellKind::Root);
    root = cell.get();
    nameToCell[root->name] = root;
    cells.push_back(std::move(cell));
    return root;
}

Buffer* ClockTree::addBuffer(std::string name, std::string type) {
    auto cell = std::make_unique<Buffer>(std::move(name), std::move(type));
    Buffer* buffer = cell.get();
    nameToCell[buffer->name] = buffer;
    nameToType[buffer->name] = buffer->type;
    cells.push_back(std::move(cell));
    return buffer;
}

DFF* ClockTree::addDFF(std::string name) {
    auto cell = std::make_unique<DFF>(std::move(name));
    DFF* dff = cell.get();
    nameToCell[dff->name] = dff;
    dffToSSDelay[dff->name] = 0.0;
    dffToFFDelay[dff->name] = 0.0;
    cells.push_back(std::move(cell));
    return dff;
}

void ClockTree::setLiberty(const Liberty* liberty) {
    this->liberty = liberty;
}

void ClockTree::connect(Cell* parent, Cell* child) {
    parent->addChild(child);
}

double ClockTree::calculateClockDelay(const std::string& dffName, Corner corner) {
    Cell* cell = findCell(dffName);
    if (cell == nullptr || !cell->isDFF()) {
        throw std::invalid_argument("ClockTree::calculateClockDelay: unknown DFF " + dffName);
    }

    double delay = 0.0;
    for (Cell* current = cell->parent; current != nullptr && !current->isRoot(); current = current->parent) {
        if (!current->isBuffer()) {
            throw std::logic_error("ClockTree::calculateClockDelay: non-buffer cell on clock path");
        }

        Buffer* buffer = static_cast<Buffer*>(current);
        const CellType* cellType = liberty->findCellType(nameToType[buffer->name]);

        const std::vector<double>& delays = cellType->delays(corner);
        size_t fanoutIndex = static_cast<size_t>(buffer->fanout - 1);

        delay += delays[fanoutIndex];
    }

    if (corner == Corner::SS) {
        dffToSSDelay[dffName] = delay;
    } else {
        dffToFFDelay[dffName] = delay;
    }
    return delay;
}
