#include "liberty.h"

#include <utility>

CellType::CellType() = default;

CellType::CellType(
    std::string name,
    double width,
    double height,
    std::vector<double> ssDelay,
    std::vector<double> ffDelay
)
    : name(std::move(name)),
      width(width),
      height(height),
      ssDelay(std::move(ssDelay)),
      ffDelay(std::move(ffDelay)) {}

double CellType::area() const {
    return width * height;
}

int CellType::maxFanout() const {
    return ssDelay.size();
}

const std::vector<double>& CellType::delays(Corner corner) const {
    return corner == Corner::SS ? ssDelay : ffDelay;
}

void Liberty::addCellType(CellType cellType) {
    cellTypes[cellType.name] = std::move(cellType);
}

const CellType* Liberty::findCellType(const std::string& name) const 
{
    auto iter = cellTypes.find(name);
    if (iter == cellTypes.end()) {
        return nullptr;
    }
    return &iter->second;
}
