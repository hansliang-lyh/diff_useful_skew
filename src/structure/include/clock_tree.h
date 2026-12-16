#ifndef _CLOCK_TREE_H
#define _CLOCK_TREE_H

#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

#include "cell.h"
#include "liberty.h"

using namespace std;

class ClockTree {
public:
    string rootName;
    Cell* root = nullptr;
    vector<unique_ptr<Cell>> cells;
    unordered_map<string, Cell*> nameToCell;
    int nextNewBuf = 0; // running index for NEW_BUF_<k> naming
    unordered_map<string, double> dffToSSDelay;   // clock-delay cache (calculateClockDelay)
    unordered_map<string, double> dffToFFDelay;
    unordered_map<string, string> nameToType;
    const Liberty* liberty = nullptr;

    ClockTree() = default;
    ClockTree(const string& fileName);
    Cell* findCell(const string& name) const;
    Cell* addRoot(string name);
    Buffer* addBuffer(string name, string type);
    DFF* addDFF(string name);
    void setLiberty(const Liberty* liberty);
    double calculateClockDelay(const string& dffName, Corner corner);

    Buffer* BranchMerging(Cell* source, vector<Cell*>& sinks, const CellType* cellType);
    void BufferRemoval(Cell* buffer);
    void SeriesInsert(Cell* cell, int extra, const string& type);
    bool MergeChainPrefixes(Cell* parent, const vector<Cell*>& roots,
                            int sharedDepth, const vector<string>& types);

    void connect(Cell* parent, Cell* child);
    void writeToFile(const string& fileName) const;
};

#endif
