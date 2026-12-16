#ifndef __LIBERTY_H__
#define __LIBERTY_H__

#include <string>
#include <unordered_map>
#include <vector>

enum class Corner {
    SS,
    FF,
};

class CellType {
public:
    std::string name;
    double width = 0.0;
    double height = 0.0;
    std::vector<double> ssDelay;
    std::vector<double> ffDelay;

    CellType();
    CellType(
        std::string name,
        double width,
        double height,
        std::vector<double> ssDelay,
        std::vector<double> ffDelay
    );

    double area() const;
    int maxFanout() const;

    const std::vector<double>& delays(Corner corner) const;
};

class Liberty {
public:
    std::unordered_map<std::string, CellType> cellTypes;

    Liberty() = default;
    Liberty(const std::string& fileName);

    void addCellType(CellType cellType);
    const CellType* findCellType(const std::string& name) const;
};



#endif
