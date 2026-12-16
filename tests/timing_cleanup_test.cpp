#include <cassert>
#include <cmath>
#include <iostream>

#include "clock_tree.h"
#include "liberty.h"
#include "timing_cleanup.h"
#include "timing_engine.h"
#include "timing_path.h"

static void testRepairsSingleSetupViolation()
{
    ClockTree tree;
    Cell* root = tree.addRoot("ROOT");
    Buffer* launchBuffer = tree.addBuffer("LAUNCH_BUF", "FAST");
    Buffer* captureBuffer = tree.addBuffer("CAPTURE_BUF", "FAST");
    DFF* launch = tree.addDFF("LAUNCH");
    DFF* capture = tree.addDFF("CAPTURE");
    tree.connect(root, launchBuffer);
    tree.connect(root, captureBuffer);
    tree.connect(launchBuffer, launch);
    tree.connect(captureBuffer, capture);

    Liberty liberty;
    liberty.addCellType(CellType("FAST", 1.0, 1.0, {0.01}, {0.01}));
    liberty.addCellType(CellType("SLOW", 2.0, 1.0, {0.05}, {0.02}));
    tree.setLiberty(&liberty);

    TimingReport ss(Corner::SS, 0.1);
    TimingReport ff(Corner::FF, 0.1);
    ss.addPath(TimingPath("Path1", "LAUNCH", "CAPTURE", 0.10));
    ff.addPath(TimingPath("Path1", "LAUNCH", "CAPTURE", 0.05));

    TimingEngine engine(&tree, &liberty, &ss, &ff);
    engine.build();
    ForwardResult before = engine.forward();
    assert(before.setupWNS < 0.0);

    TimingCleanupStats stats = repairFinalTimingByRetype(engine);
    ForwardResult after = engine.forward();
    assert(stats.initialViolations == 1);
    assert(stats.finalViolations == 0);
    assert(stats.acceptedMoves == 1);
    assert(stats.hasFinalResult);
    assert(stats.finalResult.setupWNS == after.setupWNS);
    assert(after.setupWNS == 0.0);
    assert(captureBuffer->type == "SLOW");
    assert(launchBuffer->type == "FAST");
}

static void testStopsWhenExclusiveRetypeCannotHelp()
{
    ClockTree tree;
    Cell* root = tree.addRoot("ROOT");
    Buffer* buffer = tree.addBuffer("BUF", "FAST");
    DFF* sink = tree.addDFF("SINK");
    tree.connect(root, buffer);
    tree.connect(buffer, sink);

    Liberty liberty;
    liberty.addCellType(CellType("FAST", 1.0, 1.0, {0.01}, {0.01}));
    liberty.addCellType(CellType("SLOW", 2.0, 1.0, {0.05}, {0.02}));
    tree.setLiberty(&liberty);

    TimingReport ss(Corner::SS, 0.1);
    TimingReport ff(Corner::FF, 0.1);
    ss.addPath(TimingPath("Path1", "SINK", "SINK", 0.10));
    ff.addPath(TimingPath("Path1", "SINK", "SINK", 0.05));

    TimingEngine engine(&tree, &liberty, &ss, &ff);
    TimingCleanupStats stats = repairFinalTimingByRetype(engine);
    assert(stats.initialViolations == 1);
    assert(stats.finalViolations == 1);
    assert(stats.acceptedMoves == 0);
    assert(stats.hasFinalResult);
    assert(buffer->type == "FAST");
}

int main()
{
    testRepairsSingleSetupViolation();
    testStopsWhenExclusiveRetypeCannotHelp();
    std::cout << "timing cleanup tests passed\n";
    return 0;
}
