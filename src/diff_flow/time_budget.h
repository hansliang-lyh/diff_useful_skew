#ifndef TIME_BUDGET_H
#define TIME_BUDGET_H
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <thread>

// Contest rule (spec sec. 6, rule 3): every testcase must finish -- INCLUDING file reading -- inside
// 10 minutes, or that testcase scores ZERO. 600 s is therefore a cliff, not a target: overshooting
// it by one second costs the whole case. TIME_LIMIT_SEC below is the time we AIM to finish by, set
// deliberately under the cliff so a grading machine slower than the dev box still lands inside it.
constexpr double kContestHardLimitSec = 600.0;
constexpr double kDefaultTargetSec = 585.0;   // 30 s of headroom under the hard limit
// Bounds on the measured finalize reserve. The floor is the old fixed value, which is right for the
// small public testcases; the cap stops one pathological measurement from eating the whole run.
constexpr double kReserveFloorSec = 10.0;
constexpr double kReserveCapSec = 120.0;
// When the watchdog gives up and kills the process. Above the 570 s target so it only ever fires
// when the cooperative budget has already failed, below the 600 s cliff by enough to cover process
// teardown on a loaded machine.
constexpr double kWatchdogFireSec = 595.0;

// A wall-clock point that work must stop by, plus the question callers actually need answered:
// "is there room for one more chunk of work costing `cost` seconds?".
//
// Asking BEFORE the chunk is the whole point. The contract this replaces -- a bare
// `std::function<bool()>` meaning "has the deadline passed?" -- could only ever notice an overrun
// after paying for it, so the worst-case overshoot was one full chunk. On a big design one optimizer
// epoch is seconds, so that overshoot scaled with the input and was exactly what blew the limit.
class Deadline
{
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    // Default: unbounded, matching the old default-constructed std::function ("never expires"), so
    // callers that pass no deadline -- the unit tests, mostly -- still run to completion.
    Deadline() : at_(TimePoint::max()) {}
    explicit Deadline(TimePoint at) : at_(at) {}

    bool unbounded() const { return at_ == TimePoint::max(); }
    bool expired() const { return !unbounded() && Clock::now() >= at_; }
    double remaining() const
    {
        if (unbounded()) return 1e300;
        return std::chrono::duration<double>(at_ - Clock::now()).count();
    }
    bool fits(double cost) const { return remaining() > cost; }
    TimePoint at() const { return at_; }

    // Give back the tail of this deadline. Used to reserve room for post-loop work that CANNOT be
    // skipped -- materializeGroups + projectToLegalTree discretize the soft solution into a legal
    // tree, so skipping them throws the whole stage away -- which means the loop above has to stop
    // early enough to leave room for them rather than be cut off mid-flight.
    Deadline shrunkBy(double seconds) const
    {
        return unbounded() ? Deadline() : Deadline(at_ - toDuration(seconds));
    }

    static Clock::duration toDuration(double value)
    {
        return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(value));
    }

private:
    TimePoint at_;
};

// Rolling wall-time estimate for one repeated chunk of work (an optimizer epoch, a heuristic step).
//
// Seeded from a measured proxy rather than started empty: the FIRST chunk is the one with no
// history, and on a huge design it is also the one most likely to overrun, so a cold start is
// precisely the case that must not be guessed.
class ChunkCost
{
public:
    explicit ChunkCost(double seedSeconds = 0.0)
        : ema_(std::max(0.0, seedSeconds)), last_(std::max(0.0, seedSeconds)) {}

    void observe(double seconds)
    {
        const double alpha = 0.3;
        seconds = std::max(0.0, seconds);
        last_ = seconds;
        ema_ = samples_ == 0 ? seconds : alpha * seconds + (1.0 - alpha) * ema_;
        samples_++;
    }

    // max(smoothed, most recent), then a safety factor. Taking the most recent as well as the EMA
    // means a chunk that just got slower is respected immediately -- the every-10th-epoch detailed
    // log adds a third full forward, and an Adam slot table rehash lands on one arbitrary epoch --
    // while the EMA stops one unusually fast chunk from dragging the estimate down.
    double estimate() const
    {
        const double safety = 1.15;
        return safety * std::max(ema_, last_);
    }
    int samples() const { return samples_; }

private:
    double ema_ = 0.0;
    double last_ = 0.0;
    int samples_ = 0;
};

class TimeBudget
{
public:
    using Clock = std::chrono::steady_clock;
    using TimePoint = Clock::time_point;

    TimeBudget()
        : start_(Clock::now()),
          total_(envSeconds("TIME_LIMIT_SEC", kDefaultTargetSec)),
          reserve_(envSeconds("FINALIZE_RESERVE_SEC", kReserveFloorSec)),
          reservePinned_(envIsSet("FINALIZE_RESERVE_SEC"))
    {
        if (total_ > kContestHardLimitSec)
            std::fprintf(stderr,
                         "WARNING: TIME_LIMIT_SEC=%.1f is at or past the %.0f s contest limit;"
                         " a testcase that reaches it scores zero\n",
                         total_, kContestHardLimitSec);
    }

    TimePoint start() const { return start_; }
    TimePoint globalDeadline() const { return start_ + seconds(total_); }

    // finalize() redoes exactly three things the pipeline has already paid for once: a full tree
    // write, an engine.build(), and a forward(). So measure them instead of guessing -- the fallback
    // write at the top of the pipeline writes the very same tree, and the baseline build/forward
    // walks the very same graph.
    //
    // Doubled because finalize's copies are bigger: the output tree carries the inserted NEW_BUFs,
    // and finalize additionally runs validateLegalClockTree, a sweep of comparable cost. The old
    // fixed 10 s covered all of that only because the public testcases are small; on a 75 MB tree it
    // did not, and a finalize that starts too late blows the hard limit at the very last moment,
    // when there is nothing left to give back.
    void setFinalizeReserve(double writeSeconds, double buildSeconds, double forwardSeconds)
    {
        if (reservePinned_) return;   // an explicit env value wins outright, so A/B runs stay pinnable
        double measured = 2.0 * (writeSeconds + buildSeconds + forwardSeconds) + 2.0;
        reserve_ = std::min(kReserveCapSec, std::max(kReserveFloorSec, measured));
        std::fprintf(stderr,
                     "[TIME] stage=reserve finalize_reserve_sec=%.3f write_sec=%.3f"
                     " build_sec=%.3f forward_sec=%.3f\n",
                     reserve_, writeSeconds, buildSeconds, forwardSeconds);
    }
    double finalizeReserve() const { return reserve_; }

    // The instant optimization must stop so finalize still fits.
    TimePoint workDeadline() const { return globalDeadline() - seconds(reserve_); }
    double remainingWork() const
    {
        return std::chrono::duration<double>(workDeadline() - Clock::now()).count();
    }
    bool expired(TimePoint deadline) const { return Clock::now() >= deadline; }
    bool workExpired() const { return Clock::now() >= workDeadline(); }

    // A stage gets `share` of what is ACTUALLY left -- after setting aside `tailReserve` for stages
    // that must still run after it -- capped at `cap`.
    //
    // Deriving the budget from the remaining time rather than from a constant is what makes a slow
    // parse shrink every stage proportionally. The constants this replaces (260/260/10/10) each took
    // their full allowance no matter what came before, because the deadline was computed from
    // now(); the only coupling between stages was the single global clamp, which does not share the
    // shortfall out fairly -- it just starves whichever stages happen to be last.
    Deadline stageDeadline(double cap, double share, double tailReserve = 0.0) const
    {
        double available = std::max(0.0, remainingWork() - tailReserve);
        double budget = std::max(0.0, std::min(cap, share * available));
        return Deadline(std::min(Clock::now() + seconds(budget), workDeadline()));
    }

    static bool envIsSet(const char* name)
    {
        const char* value = std::getenv(name);
        return value != nullptr && *value != '\0';
    }
    static double envSeconds(const char* name, double fallback)
    {
        const char* value = std::getenv(name);
        if (!value || !*value) return fallback;
        char* end = nullptr;
        double parsed = std::strtod(value, &end);
        if (*end != '\0' || parsed < 0.0) {
            std::fprintf(stderr, "ERROR: %s must be a non-negative number\n", name);
            std::exit(2);
        }
        return parsed;
    }
    static double elapsed(TimePoint since)
    {
        return std::chrono::duration<double>(Clock::now() - since).count();
    }

private:
    static Clock::duration seconds(double value)
    {
        return std::chrono::duration_cast<Clock::duration>(std::chrono::duration<double>(value));
    }
    TimePoint start_;
    double total_, reserve_;
    bool reservePinned_;
};

// Last-resort guarantee that the process ends before the contest cliff.
//
// Every other guard in this codebase is COOPERATIVE: it can only stop work between chunks, so a
// single chunk whose cost was mis-estimated runs to completion regardless. That is not hypothetical
// -- on testcase8 the sizing projection cost 2.06x its reserve and nothing could interrupt it. This
// thread is the one mechanism that does not ask permission.
//
// Exiting is safe at any point after the pipeline's fallback write: a legal, scoreable tree is on
// disk from before optimization began, and every write since is atomic (write to .tmp, then
// rename), so the output file is never a torn half-write -- at worst it holds the previous good
// version. A stale .tmp may be left behind; nothing reads it.
//
// WATCHDOG_SEC overrides the fire time; 0 disables the thread entirely.
inline void startWatchdog(const TimeBudget& budget)
{
    const double fireAt = TimeBudget::envSeconds("WATCHDOG_SEC", kWatchdogFireSec);
    if (fireAt <= 0.0) return;
    const TimeBudget::TimePoint deadline =
        budget.start() + std::chrono::duration_cast<TimeBudget::Clock::duration>(
                             std::chrono::duration<double>(fireAt));
    std::thread([deadline, fireAt] {
        std::this_thread::sleep_until(deadline);
        std::fprintf(stderr,
                     "[TIME] stage=watchdog status=fired fire_sec=%.1f"
                     " -- forcing exit to stay inside the %.0f s contest limit;"
                     " the output file holds the last completed write\n",
                     fireAt, kContestHardLimitSec);
        std::fflush(stderr);
        std::fflush(stdout);
        std::_Exit(0);
    }).detach();
}

class StageTimer
{
public:
    explicit StageTimer(const char* stage) : stage_(stage), start_(TimeBudget::Clock::now()) {}
    ~StageTimer() { if (!reported_) report("completed"); }

    // Record what this stage was ALLOWED, so the log shows the schedule the budget chose and not
    // just what it spent. Without it a run that finished early and a run that was starved look
    // identical after the fact.
    void setBudget(double budgetSeconds, const TimeBudget* owner = nullptr)
    {
        budget_ = budgetSeconds;
        owner_ = owner;
    }
    void report(const char* status, int epochs = -1)
    {
        if (reported_) return;
        std::fprintf(stderr, "[TIME] stage=%s status=%s time_sec=%.3f", stage_, status,
                     TimeBudget::elapsed(start_));
        if (epochs >= 0) std::fprintf(stderr, " epochs=%d", epochs);
        if (budget_ >= 0.0) std::fprintf(stderr, " budget_sec=%.3f", budget_);
        if (owner_) std::fprintf(stderr, " remaining_sec=%.3f", owner_->remainingWork());
        std::fprintf(stderr, "\n");
        reported_ = true;
    }

private:
    const char* stage_;
    TimeBudget::TimePoint start_;
    double budget_ = -1.0;
    const TimeBudget* owner_ = nullptr;
    bool reported_ = false;
};
#endif
