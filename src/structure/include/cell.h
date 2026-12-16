#ifndef CELL_H
#define CELL_H

#include <string>
#include <vector>

enum class CellKind {
    Root,
    Buffer,
    DFF,
};

class Cell {
public:
    std::string name;
    CellKind kind = CellKind::Root;
    Cell* parent = nullptr;
    std::vector<Cell*> children;
    int fanout = 0;

    Cell();
    Cell(std::string name, CellKind kind);
    virtual ~Cell();

    bool isRoot() const;
    bool isBuffer() const;
    bool isDFF() const;

    void addChild(Cell* child);
};

class Buffer : public Cell {
public:
    std::string type;

    Buffer();
    Buffer(std::string name, std::string type);
};

class DFF : public Cell {
public:
    DFF();
    DFF(std::string name);
};


#endif
