#include "clock_tree.h"
#include "liberty.h"
#include "timing_path.h"

#include <fstream>
#include <sstream>
#include <string>
#include <vector>

ClockTree::ClockTree(const std::string& fileName) {
    std::ifstream input(fileName);

    std::vector<Cell*> lastCellAtLevel;
    std::string line;
    while (std::getline(input, line)) {
        if (line.empty()) {
            continue;
        }

        if (line.rfind("Root:", 0) == 0) {
            // inputs are CRLF: trim the trailing '\r' (and stray spaces) so the
            // root name does not carry a carriage return into the output.
            std::string rootNameStr = line.substr(6);
            while (!rootNameStr.empty() &&
                   (rootNameStr.back() == '\r' || rootNameStr.back() == ' '))
                rootNameStr.pop_back();
            addRoot(rootNameStr);
            lastCellAtLevel.clear();
            lastCellAtLevel.push_back(root);
            continue;
        }

        // lines are indented with tabs; locate the '[' instead of assuming
        // it sits at a fixed column, otherwise stoi() chokes on the tabs.
        size_t levelBegin = line.find('[');
        size_t levelEnd = line.find(']');
        int level = std::stoi(line.substr(levelBegin + 1, levelEnd - levelBegin - 1));

        size_t nameBegin = levelEnd + 2;
        size_t typeBegin = line.find('(', nameBegin);
        std::string name = line.substr(nameBegin, typeBegin - nameBegin - 1);

        size_t typeEnd = line.find(')', typeBegin);
        std::string type = line.substr(typeBegin + 1, typeEnd - typeBegin - 1);

        Cell* cell = nullptr;
        if (line.find("(SINK)") != std::string::npos) {
            cell = addDFF(name);
        } else {
            cell = addBuffer(name, type);
        }

        connect(lastCellAtLevel[level - 1], cell);

        if (lastCellAtLevel.size() <= static_cast<size_t>(level)) {
            lastCellAtLevel.resize(level + 1);
        }
        lastCellAtLevel[level] = cell;
        lastCellAtLevel.resize(level + 1);
    }
}

Liberty::Liberty(const std::string& fileName) {
    std::ifstream input(fileName);

    std::string name;
    double width = 0.0;
    double height = 0.0;
    std::vector<double> ssDelay;
    std::vector<double> ffDelay;

    std::string line;
    while (std::getline(input, line)) {
        std::stringstream ss(line);
        std::string keyword;
        ss >> keyword;

        if (keyword.rfind("cell", 0) == 0) {   // "cell (NAME)" OR "cell(NAME)": tolerate a missing
            // space. Read the name from between '(' and ')' on the FULL line, not the next >> token
            // -- otherwise "cell(NAME)" is one token, fails the == "cell" test, and this cell's
            // SS_DELAY gets appended to the PREVIOUS cell (silently doubling its maxFanout).
            size_t lp = line.find('(');
            size_t rp = line.find(')');
            if (lp != std::string::npos && rp != std::string::npos && rp > lp)
                name = line.substr(lp + 1, rp - lp - 1);
            ssDelay.clear();
            ffDelay.clear();
        } else if (keyword == "SIZE") {
            std::string by;
            ss >> width >> by >> height;
        } else if (keyword == "SS_DELAY") {
            double delay = 0.0;
            while (ss >> delay) {
                ssDelay.push_back(delay);
            }
        } else if (keyword == "FF_DELAY") {
            double delay = 0.0;
            while (ss >> delay) {
                ffDelay.push_back(delay);
            }
        } else if (keyword == "}") {
            addCellType(CellType(name, width, height, ssDelay, ffDelay));
        }
    }
}

// Supports compact reports and the multi-line description-example format.
TimingReport::TimingReport(const std::string& fileName, Corner corner)
    : corner(corner) {
    std::ifstream input(fileName);

    std::string pendingName, pendingLaunch, pendingCapture;
    int pendingStage = 0;
    std::string line;
    while (std::getline(input, line)) {
        if (line.rfind("Clock Period", 0) == 0) {
            size_t colon = line.find(':');
            clockPeriod = std::stod(line.substr(colon + 1));
            continue;
        }
        // the "#Path ... -> ..." header line also contains "->"; skip it
        if (line.empty() || line[0] == '#') {
            continue;
        }
        std::stringstream ss(line);
        std::vector<std::string> tokens;
        std::string token;
        while (ss >> token) {
            tokens.push_back(token);
        }

        int arrow = -1;
        for (size_t i = 0; i < tokens.size(); i++) {
            if (tokens[i] == "->") {
                arrow = static_cast<int>(i);
            }
        }

        if (arrow >= 1 && arrow + 1 < static_cast<int>(tokens.size())) {
            double dataPathDelay = 0.0;
            std::stringstream delay(tokens.back());
            if (delay >> dataPathDelay)
                addPath(TimingPath(tokens[0], tokens[arrow - 1],
                                   tokens[arrow + 1], dataPathDelay));
            pendingStage = 0;
            continue;
        }

        if (!tokens.empty() && tokens[0].rfind("Path", 0) == 0
            && line.find(':') != std::string::npos) {
            pendingName = tokens[0];
            pendingStage = 1;
            continue;
        }
        if (pendingStage == 1 && tokens.size() == 1) {
            pendingLaunch = tokens[0];
            pendingStage = 2;
        } else if (pendingStage == 2 && tokens.size() == 1
                   && tokens[0] == "->") {
            pendingStage = 3;
        } else if (pendingStage == 3 && tokens.size() == 1) {
            pendingCapture = tokens[0];
            pendingStage = 4;
        } else if (pendingStage == 4 && tokens.size() == 1) {
            double dataPathDelay = 0.0;
            std::stringstream delay(tokens[0]);
            if (delay >> dataPathDelay)
                addPath(TimingPath(pendingName, pendingLaunch,
                                   pendingCapture, dataPathDelay));
            pendingStage = 0;
        }
    }
}
