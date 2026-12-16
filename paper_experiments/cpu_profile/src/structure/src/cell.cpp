#include "cell.h"

#include <utility>


Cell::Cell() = default;

Cell::Cell(std::string name, CellKind kind)
    : name(std::move(name)), kind(kind) {}

Cell::~Cell() = default;

bool Cell::isRoot() const {
    return kind == CellKind::Root;
}

bool Cell::isBuffer() const {
    return kind == CellKind::Buffer;
}

bool Cell::isDFF() const {
    return kind == CellKind::DFF;
}

void Cell::addChild(Cell* child) {
    children.push_back(child);
    fanout += 1;
    child->parent = this;
}

Buffer::Buffer() : Cell("", CellKind::Buffer) {}

Buffer::Buffer(std::string name, std::string type)
    : Cell(std::move(name), CellKind::Buffer), type(std::move(type)) {}

DFF::DFF() : Cell("", CellKind::DFF) {}

DFF::DFF(std::string name) : Cell(std::move(name), CellKind::DFF) {}
