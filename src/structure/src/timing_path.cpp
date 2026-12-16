#include "timing_path.h"

#include <utility>

TimingPath::TimingPath() = default;

TimingPath::TimingPath(
    std::string name,
    std::string launchDFF,
    std::string captureDFF,
    double dataPathDelay
)
    : name(std::move(name)),
      launchDFF(std::move(launchDFF)),
      captureDFF(std::move(captureDFF)),
      dataPathDelay(dataPathDelay) {}

TimingReport::TimingReport() = default;

TimingReport::TimingReport(Corner corner, double clockPeriod)
    : corner(corner), clockPeriod(clockPeriod) {}

void TimingReport::addPath(TimingPath path) {
    paths.push_back(std::move(path));
}
