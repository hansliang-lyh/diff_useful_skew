#ifndef TIMING_PATH_H
#define TIMING_PATH_H

#include <string>
#include <vector>

#include "liberty.h"

class TimingPath {
public:
    std::string name;
    std::string launchDFF;
    std::string captureDFF;
    double dataPathDelay = 0.0;

    TimingPath();
    TimingPath(
        std::string name,
        std::string launchDFF,
        std::string captureDFF,
        double dataPathDelay
    );
};

class TimingReport {
public:
    Corner corner = Corner::SS;
    double clockPeriod = 0.0;
    std::vector<TimingPath> paths;

    TimingReport();
    TimingReport(Corner corner, double clockPeriod);
    TimingReport(const std::string& fileName, Corner corner);

    void addPath(TimingPath path);
};

#endif
