#include "clock_tree.h"

#include <fstream>



void writeCell(std::ofstream& output, Cell* cell, int level) {
    // format requires one tab of indentation per level (spec QA A5)
    std::string indent(level, '\t');

    if (cell->isDFF()) {
        output << indent << "[" << level << "] " << cell->name << " (FIFO) (SINK)\n";
        return;
    }

    Buffer* buffer = static_cast<Buffer*>(cell);
    output << indent << "[" << level << "] " << buffer->name << " (" << buffer->type << ")\n";
    for (Cell* child : buffer->children) {
        writeCell(output, child, level + 1);
    }
}



void ClockTree::writeToFile(const std::string& fileName) const {
    std::ofstream output(fileName);
    output << "Root: " << rootName << "\n";

    for (Cell* child : root->children) {
        writeCell(output, child, 1);
    }
}
