#include "timing_export.h"

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iterator>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "optimizer.h"
#include "timing_engine.h"

namespace fs = std::filesystem;

namespace
{

template <typename T> struct NpyDescr;
template <> struct NpyDescr<double> { static constexpr const char* value = "<f8"; };
template <> struct NpyDescr<int32_t> { static constexpr const char* value = "<i4"; };
template <> struct NpyDescr<int8_t> { static constexpr const char* value = "|i1"; };

// NPY format 1.0: magic, version, little-endian header length, a Python dict
// literal padded with spaces to a 64-byte boundary, then raw C-order data.
template <typename T>
void writeNpy(const fs::path& path, const std::vector<T>& data,
              const std::vector<size_t>& shape)
{
    std::string shapeText = "(";
    for (size_t i = 0; i < shape.size(); i++)
        shapeText += (i ? ", " : "") + std::to_string(shape[i]);
    if (shape.size() == 1) shapeText += ",";
    shapeText += ")";

    std::string header = std::string("{'descr': '") + NpyDescr<T>::value
                       + "', 'fortran_order': False, 'shape': " + shapeText + ", }";
    const size_t preamble = 10;
    size_t padding = (64 - (preamble + header.size() + 1) % 64) % 64;
    header += std::string(padding, ' ') + "\n";

    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error("cannot write " + path.string());
    out.write("\x93NUMPY\x01\x00", 8);
    uint16_t length = static_cast<uint16_t>(header.size());
    char lengthBytes[2] = {static_cast<char>(length & 0xff),
                           static_cast<char>(length >> 8)};
    out.write(lengthBytes, 2);
    out.write(header.data(), static_cast<std::streamsize>(header.size()));
    out.write(reinterpret_cast<const char*>(data.data()),
              static_cast<std::streamsize>(data.size() * sizeof(T)));
}

struct ExportPlan
{
    std::string root;
    std::set<std::pair<std::string, int>> points;
    size_t written = 0;
    bool exitWhenDone = false;
};

ExportPlan& plan()
{
    static ExportPlan instance = [] {
        ExportPlan parsed;
        const char* dir = std::getenv("TIMING_EXPORT_DIR");
        if (dir == nullptr || *dir == '\0') return parsed;
        parsed.root = dir;
        const char* at = std::getenv("TIMING_EXPORT_AT");
        std::string list = (at && *at) ? at : "topology_interp:0";
        std::stringstream stream(list);
        std::string item;
        while (std::getline(stream, item, ','))
        {
            size_t colon = item.rfind(':');
            if (colon == std::string::npos)
                throw std::runtime_error("TIMING_EXPORT_AT item needs <stage>:<epoch>: " + item);
            parsed.points.insert({item.substr(0, colon), std::stoi(item.substr(colon + 1))});
        }
        const char* exitFlag = std::getenv("TIMING_EXPORT_EXIT");
        parsed.exitWhenDone = exitFlag && std::string(exitFlag) == "1";
        return parsed;
    }();
    return instance;
}

struct Dims
{
    size_t G = 0, P = 0, T = 0, F = 0, K = 0, S = 0, L = 0;
};

Dims dimsOf(const TimingEngine& engine)
{
    Dims dims;
    dims.G = engine.graph.size();
    dims.P = engine.paths.size();
    dims.T = engine.bufLib.size();
    dims.F = engine.typeFamilies.size();
    for (const NodeState* node : engine.graph)
        dims.K = std::max(dims.K, node->membership.cand.size());
    for (const std::vector<int>& family : engine.typeFamilies)
        dims.S = std::max(dims.S, family.size());
    for (int length : engine.delayRowLength)
        dims.L = std::max(dims.L, static_cast<size_t>(length));
    return dims;
}

std::unordered_map<const NodeState*, int32_t> graphIndex(const TimingEngine& engine)
{
    std::unordered_map<const NodeState*, int32_t> index;
    index.reserve(engine.graph.size());
    for (size_t i = 0; i < engine.graph.size(); i++)
        index[engine.graph[i]] = static_cast<int32_t>(i);
    return index;
}

bool isRoot(const NodeState& node) { return node.cell && !node.orgParent; }

// One [G, width] double array filled per node by `fill(node, row)`.
void writeNodeRows(const fs::path& path, const TimingEngine& engine, size_t width,
                   const std::function<void(const NodeState&, double*)>& fill)
{
    std::vector<double> data(engine.graph.size() * width, 0.0);
    for (size_t i = 0; i < engine.graph.size(); i++)
        fill(*engine.graph[i], data.data() + i * width);
    writeNpy(path, data, {engine.graph.size(), width});
}

// The five trainable parameter groups. `value(param)` maps a parameter's
// storage to what is written (the parameter itself, or an Adam moment).
void writeParameters(const fs::path& dir, const std::string& prefix,
                     const TimingEngine& engine, const Dims& dims,
                     const std::function<double(const double&)>& value)
{
    writeNodeRows(dir / (prefix + "logits.npy"), engine, dims.T,
                  [&](const NodeState& node, double* row) {
        for (size_t t = 0; t < dims.T; t++) row[t] = value(node.logits[t]);
    });
    writeNodeRows(dir / (prefix + "family_logits.npy"), engine, dims.F,
                  [&](const NodeState& node, double* row) {
        for (size_t f = 0; f < dims.F; f++)
            row[f] = value(node.typeInterpolation.familyLogits[f]);
    });
    writeNodeRows(dir / (prefix + "family_indices.npy"), engine, dims.F,
                  [&](const NodeState& node, double* row) {
        for (size_t f = 0; f < dims.F; f++)
            row[f] = value(node.typeInterpolation.familyIndices[f]);
    });
    writeNodeRows(dir / (prefix + "membership_logits.npy"), engine, dims.K,
                  [&](const NodeState& node, double* row) {
        for (size_t k = 0; k < node.membership.logits.size(); k++)
            row[k] = value(node.membership.logits[k]);
    });
    writeNodeRows(dir / (prefix + "n.npy"), engine, 1,
                  [&](const NodeState& node, double* row) { row[0] = value(node.n); });
}

void writeStatic(const fs::path& dir, const DifferentiableFlow& flow, const Dims& dims)
{
    const TimingEngine& engine = *flow.engine;
    const auto index = graphIndex(engine);
    const size_t G = dims.G;

    // node_kind: 0 root, 1 buffer, 2 DFF sink, 3 auxiliary slot.
    std::vector<int8_t> kind(G), isLeaf(G), trainable(G), trainableN(G);
    std::vector<int32_t> owner(G), slotPosition(G, -1), level(G), candCount(G);
    std::vector<int32_t> cand(G * dims.K, -1);
    std::vector<double> nMin(G);
    for (size_t i = 0; i < G; i++)
    {
        const NodeState& node = *engine.graph[i];
        kind[i] = !node.cell ? 3 : node.cell->isBuffer() ? 1 : node.cell->isDFF() ? 2 : 0;
        isLeaf[i] = node.cell && node.cell->children.empty();
        trainable[i] = !isRoot(node);
        trainableN[i] = flow.nLearningRate != 0.0 && (!flow.groupOnlyN || !node.cell);
        level[i] = node.dependencyLevel;
        nMin[i] = node.nMin;
        candCount[i] = static_cast<int32_t>(node.membership.cand.size());
        for (size_t k = 0; k < node.membership.cand.size(); k++)
            cand[i * dims.K + k] = index.at(node.membership.cand[k]);
        owner[i] = static_cast<int32_t>(i);
    }
    // Slots follow their owner in graph order; resolve owner and position.
    for (const NodeState& node : engine.nodes)
        for (size_t s = 0; s < node.slots.size(); s++)
        {
            int32_t slot = index.at(&node.slots[s]);
            owner[slot] = index.at(&node);
            slotPosition[slot] = static_cast<int32_t>(s);
        }
    // One name per graph node; a slot is "<owner cell>#slot<position>".
    {
        std::ofstream names(dir / "names.txt");
        for (size_t i = 0; i < G; i++)
        {
            const NodeState& node = *engine.graph[i];
            if (node.cell) names << node.cell->name << "\n";
            else names << engine.graph[owner[i]]->cell->name << "#slot" << slotPosition[i] << "\n";
        }
    }

    writeNpy(dir / "node_kind.npy", kind, {G});
    writeNpy(dir / "is_leaf.npy", isLeaf, {G});
    writeNpy(dir / "trainable.npy", trainable, {G});
    writeNpy(dir / "trainable_n.npy", trainableN, {G});
    writeNpy(dir / "owner.npy", owner, {G});
    writeNpy(dir / "slot_position.npy", slotPosition, {G});
    writeNpy(dir / "level.npy", level, {G});
    writeNpy(dir / "cand.npy", cand, {G, dims.K});
    writeNpy(dir / "cand_count.npy", candCount, {G});
    writeNpy(dir / "n_min.npy", nMin, {G});

    // Library: delay rows padded to L with their last entry; lengths say where
    // the real table ends (interpDelayRaw clamps to the table, not to L).
    const size_t T = dims.T;
    std::vector<double> delay(T * 2 * dims.L, 0.0), unitDelay(T * 2), area(T);
    std::vector<int32_t> delayLength(T * 2), maxFanout(T);
    for (size_t t = 0; t < T; t++)
    {
        for (int corner = 0; corner < 2; corner++)
        {
            int row = static_cast<int>(t) * 2 + corner;
            int length = engine.delayRowLength[row];
            const double* table = engine.delayTableData.data() + engine.delayRowOffset[row];
            for (size_t j = 0; j < dims.L; j++)
                delay[(t * 2 + corner) * dims.L + j] =
                    length > 0 ? table[std::min<int>(static_cast<int>(j), length - 1)] : 0.0;
            delayLength[t * 2 + corner] = length;
            unitDelay[t * 2 + corner] = engine.unitDelayTable[row];
        }
        area[t] = engine.cellAreaTable[t];
        maxFanout[t] = engine.cellMaxFanoutTable[t];
    }
    writeNpy(dir / "lib_delay.npy", delay, {T, 2, dims.L});
    writeNpy(dir / "lib_delay_len.npy", delayLength, {T, 2});
    writeNpy(dir / "lib_unit_delay.npy", unitDelay, {T, 2});
    writeNpy(dir / "lib_area.npy", area, {T});
    writeNpy(dir / "lib_max_fanout.npy", maxFanout, {T});

    std::vector<int32_t> families(dims.F * dims.S, -1), familySize(dims.F);
    for (size_t f = 0; f < dims.F; f++)
    {
        familySize[f] = static_cast<int32_t>(engine.typeFamilies[f].size());
        for (size_t s = 0; s < engine.typeFamilies[f].size(); s++)
            families[f * dims.S + s] = engine.typeFamilies[f][s];
    }
    writeNpy(dir / "type_families.npy", families, {dims.F, dims.S});
    writeNpy(dir / "type_family_size.npy", familySize, {dims.F});

    std::vector<int32_t> launch(dims.P), capture(dims.P);
    std::vector<double> dataSS(dims.P), dataFF(dims.P);
    for (size_t p = 0; p < dims.P; p++)
    {
        const PathState& path = engine.paths[p];
        launch[p] = index.at(path.launch);
        capture[p] = index.at(path.capture);
        dataSS[p] = path.dataSS;
        dataFF[p] = path.dataFF;
    }
    writeNpy(dir / "path_launch.npy", launch, {dims.P});
    writeNpy(dir / "path_capture.npy", capture, {dims.P});
    writeNpy(dir / "path_data_ss.npy", dataSS, {dims.P});
    writeNpy(dir / "path_data_ff.npy", dataFF, {dims.P});
}

void writeForwardAndGradients(const fs::path& dir, const TimingEngine& engine,
                              const Dims& dims)
{
    const auto index = graphIndex(engine);
    const size_t G = dims.G;

    std::vector<int32_t> cellIdx(G), argParent(G);
    for (size_t i = 0; i < G; i++)
    {
        const NodeState& node = *engine.graph[i];
        cellIdx[i] = node.cellIdx;
        argParent[i] = node.membership.argParent ? index.at(node.membership.argParent) : -1;
    }
    writeNpy(dir / "fwd_cell_idx.npy", cellIdx, {G});
    writeNpy(dir / "fwd_arg_parent.npy", argParent, {G});

    struct Field
    {
        const char* name;
        size_t width;
        std::function<void(const NodeState&, double*)> fill;
    };
    const size_t T = dims.T, F = dims.F, K = dims.K;
    std::vector<Field> fields = {
        {"fwd_U", T, [&](const NodeState& n, double* r) { for (size_t t = 0; t < T; t++) r[t] = n.U[t]; }},
        {"fwd_Usoft", T, [&](const NodeState& n, double* r) { for (size_t t = 0; t < T; t++) r[t] = n.Usoft[t]; }},
        {"fwd_family_prob", F, [&](const NodeState& n, double* r) {
            for (size_t f = 0; f < F; f++) r[f] = n.typeInterpolation.familyProbabilities[f]; }},
        {"fwd_prob", K, [&](const NodeState& n, double* r) {
            for (size_t k = 0; k < n.membership.prob.size(); k++) r[k] = n.membership.prob[k]; }},
        {"fwd_prob_soft", K, [&](const NodeState& n, double* r) {
            for (size_t k = 0; k < n.membership.probSoft.size(); k++) r[k] = n.membership.probSoft[k]; }},
        {"fwd_fanout", 1, [&](const NodeState& n, double* r) { r[0] = n.fanout; }},
        {"fwd_load", 1, [&](const NodeState& n, double* r) { r[0] = n.load; }},
        {"fwd_delay", 2, [&](const NodeState& n, double* r) { r[0] = n.delay[0]; r[1] = n.delay[1]; }},
        {"fwd_arrival", 2, [&](const NodeState& n, double* r) { r[0] = n.arrival[0]; r[1] = n.arrival[1]; }},
        {"grad_arrival", 2, [&](const NodeState& n, double* r) { r[0] = n.gradArrival[0]; r[1] = n.gradArrival[1]; }},
        {"grad_delay", 2, [&](const NodeState& n, double* r) { r[0] = n.gradDelay[0]; r[1] = n.gradDelay[1]; }},
        {"grad_n", 1, [&](const NodeState& n, double* r) { r[0] = n.gradN; }},
        {"grad_fanout", 1, [&](const NodeState& n, double* r) { r[0] = n.gradFanout; }},
        {"grad_U", T, [&](const NodeState& n, double* r) { for (size_t t = 0; t < T; t++) r[t] = n.gradU[t]; }},
        {"grad_logits", T, [&](const NodeState& n, double* r) { for (size_t t = 0; t < T; t++) r[t] = n.gradLogits[t]; }},
        {"grad_family_logits", F, [&](const NodeState& n, double* r) {
            for (size_t f = 0; f < F; f++) r[f] = n.typeInterpolation.familyLogitGradients[f]; }},
        {"grad_family_indices", F, [&](const NodeState& n, double* r) {
            for (size_t f = 0; f < F; f++) r[f] = n.typeInterpolation.familyIndexGradients[f]; }},
        {"grad_membership_prob", K, [&](const NodeState& n, double* r) {
            for (size_t k = 0; k < n.membership.gradProb.size(); k++) r[k] = n.membership.gradProb[k]; }},
        {"grad_membership_logits", K, [&](const NodeState& n, double* r) {
            for (size_t k = 0; k < n.membership.gradLogits.size(); k++) r[k] = n.membership.gradLogits[k]; }},
    };
    for (const Field& field : fields)
        writeNodeRows(dir / (std::string(field.name) + ".npy"), engine, field.width, field.fill);

    std::vector<double> setup(dims.P), hold(dims.P), gradSetup(dims.P), gradHold(dims.P);
    for (size_t p = 0; p < dims.P; p++)
    {
        const PathState& path = engine.paths[p];
        setup[p] = path.setupSlack;
        hold[p] = path.holdSlack;
        gradSetup[p] = path.gradSetupSlack;
        gradHold[p] = path.gradHoldSlack;
    }
    writeNpy(dir / "fwd_setup_slack.npy", setup, {dims.P});
    writeNpy(dir / "fwd_hold_slack.npy", hold, {dims.P});
    writeNpy(dir / "grad_setup_slack.npy", gradSetup, {dims.P});
    writeNpy(dir / "grad_hold_slack.npy", gradHold, {dims.P});
}

// meta.json: the stage's dimensions and hyperparameters, then `extra`.
void writeMeta(const fs::path& dir, const DifferentiableFlow& flow, const Dims& dims,
               double beta1Power, double beta2Power,
               const std::vector<std::pair<std::string, double>>& extra)
{
    const TimingEngine& engine = *flow.engine;
    std::vector<std::pair<std::string, double>> fields = {
        {"G", double(dims.G)}, {"P", double(dims.P)}, {"T", double(dims.T)},
        {"F", double(dims.F)}, {"K", double(dims.K)}, {"S", double(dims.S)}, {"L", double(dims.L)},
        {"period_ss", engine.periodSS}, {"period_ff", engine.periodFF},
        {"w_setup_lse", engine.wSetupLse}, {"w_hold_lse", engine.wHoldLse},
        {"w_area", engine.wArea}, {"w_fanout", engine.wFanout},
        {"setup_lse_tau", engine.setupLseTau}, {"hold_lse_tau", engine.holdLseTau},
        {"soft_n", double(engine.softN)}, {"soft_n_k", engine.softNK},
        {"type_interp", double(engine.typeInterp)},
        {"group_only_n", double(flow.groupOnlyN)}, {"n_max", flow.nMax},
        {"n_upper", flow.groupOnlyN ? 1.0 : flow.nMax},
        {"logit_lr", flow.logitLearningRate}, {"n_lr", flow.nLearningRate},
        {"adam_beta1", flow.adam.beta1}, {"adam_beta2", flow.adam.beta2},
        {"adam_eps", flow.adam.eps},
        {"adam_beta1_power_pre", beta1Power}, {"adam_beta2_power_pre", beta2Power},
    };
    fields.insert(fields.end(), extra.begin(), extra.end());

    std::FILE* meta = std::fopen((dir / "meta.json").c_str(), "w");
    if (!meta) throw std::runtime_error("cannot write " + (dir / "meta.json").string());
    std::fprintf(meta, "{\n  \"stage\": \"%s\"", flow.stageLabel.c_str());
    for (const auto& [key, value] : fields)
        std::fprintf(meta, ",\n  \"%s\": %.17g", key.c_str(), value);
    std::fprintf(meta, "\n}\n");
    std::fclose(meta);
}

// Reads a C-order float64 NPY file written by numpy and checks its size.
std::vector<double> readNpyDoubles(const fs::path& path, size_t expectedCount)
{
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot read " + path.string());
    char magic[8];
    in.read(magic, 8);
    if (std::string(magic, 6) != "\x93NUMPY")
        throw std::runtime_error(path.string() + " is not an NPY file");
    size_t headerLength = 0;
    if (magic[6] == 1)
    {
        unsigned char bytes[2];
        in.read(reinterpret_cast<char*>(bytes), 2);
        headerLength = bytes[0] | (bytes[1] << 8);
    }
    else
    {
        unsigned char bytes[4];
        in.read(reinterpret_cast<char*>(bytes), 4);
        headerLength = bytes[0] | (bytes[1] << 8) | (bytes[2] << 16) | (size_t(bytes[3]) << 24);
    }
    std::string header(headerLength, ' ');
    in.read(header.data(), static_cast<std::streamsize>(headerLength));
    if (header.find("'<f8'") == std::string::npos || header.find("'fortran_order': False") == std::string::npos)
        throw std::runtime_error(path.string() + " must be C-order float64: " + header);
    std::vector<double> data(expectedCount);
    in.read(reinterpret_cast<char*>(data.data()), static_cast<std::streamsize>(expectedCount * sizeof(double)));
    if (in.gcount() != static_cast<std::streamsize>(expectedCount * sizeof(double)) || in.peek() != EOF)
        throw std::runtime_error(path.string() + " does not hold exactly " + std::to_string(expectedCount) + " values");
    return data;
}

// Writes `values` (one [G, width] array) back into the per-node parameter rows.
void readParameterGroup(const fs::path& path, TimingEngine& engine, size_t width,
                        const std::function<double&(NodeState&, size_t)>& slot,
                        const std::function<size_t(const NodeState&)>& used)
{
    std::vector<double> values = readNpyDoubles(path, engine.graph.size() * width);
    for (size_t i = 0; i < engine.graph.size(); i++)
    {
        NodeState& node = *engine.graph[i];
        for (size_t j = 0; j < used(node); j++) slot(node, j) = values[i * width + j];
    }
}

} // namespace

const char* externalTrainer()
{
    const char* command = std::getenv("GPU_TRAINER");
    return command && *command ? command : nullptr;
}

int runExternalTrainer(DifferentiableFlow& flow, int epochs, bool hardCheckpoint, double budgetSec)
{
    flow.bestStateBuffer.clear();
    flow.bestStateOffsets.clear();
    if (epochs <= 0) return 0;

    TimingEngine& engine = *flow.engine;
    const char* workdir = std::getenv("GPU_TRAINER_WORKDIR");
    const fs::path dir = fs::path(workdir && *workdir ? workdir : "gpu_work") / flow.stageLabel;
    fs::remove_all(dir);
    fs::create_directories(dir);

    const Dims dims = dimsOf(engine);
    writeStatic(dir, flow, dims);
    writeParameters(dir, "param_", engine, dims, [](const double& parameter) { return parameter; });
    const StageSchedule& s = flow.schedule;
    const ForwardResult& baseline = flow.contestBaseline;
    writeMeta(dir, flow, dims, flow.adam.beta1Power, flow.adam.beta2Power, {
        {"run_epochs", double(epochs)}, {"hard_checkpoint", double(hardCheckpoint)},
        {"stage_epochs", double(s.stageEpochs)}, {"stage_epoch_offset", double(s.stageEpochOffset)},
        {"logit_lr_base", s.logitLearningRate}, {"n_lr_base", s.nLearningRate},
        {"lr_decay", s.learningRateDecay},
        {"soft_k_start", s.softKStart}, {"soft_k_end", s.softKEnd},
        {"setup_tau_start", s.setupTauStart}, {"setup_tau_end", s.setupTauEnd},
        {"hold_tau_start", s.holdTauStart}, {"hold_tau_end", s.holdTauEnd},
        {"contest_alpha", flow.contestAlpha}, {"contest_beta", flow.contestBeta},
        {"contest_gamma", flow.contestGamma},
        {"baseline_area", baseline.area},
        {"baseline_setup_tns", baseline.setupTNS}, {"baseline_setup_wns", baseline.setupWNS},
        {"baseline_hold_tns", baseline.holdTNS}, {"baseline_hold_wns", baseline.holdWNS},
        // Wall-clock (unix seconds) by which best_*.npy must be written; 0 = no limit.
        {"deadline_unix", budgetSec < 1e299
            ? std::chrono::duration<double>(
                  std::chrono::system_clock::now().time_since_epoch()).count() + budgetSec
            : 0.0},
    });

    const std::string command = std::string(externalTrainer()) + " " + dir.string();
    std::fprintf(stderr, "[GPU_TRAINER] %s  (stage=%s epochs=%d G=%zu P=%zu)\n",
                 command.c_str(), flow.stageLabel.c_str(), epochs, dims.G, dims.P);
    std::fflush(stderr);
    if (std::system(command.c_str()) != 0)
        throw std::runtime_error("GPU_TRAINER failed: " + command);

    readParameterGroup(dir / "best_logits.npy", engine, dims.T,
        [](NodeState& n, size_t j) -> double& { return n.logits[j]; },
        [](const NodeState& n) { return n.logits.size(); });
    readParameterGroup(dir / "best_family_logits.npy", engine, dims.F,
        [](NodeState& n, size_t j) -> double& { return n.typeInterpolation.familyLogits[j]; },
        [](const NodeState& n) { return n.typeInterpolation.familyLogits.size(); });
    readParameterGroup(dir / "best_family_indices.npy", engine, dims.F,
        [](NodeState& n, size_t j) -> double& { return n.typeInterpolation.familyIndices[j]; },
        [](const NodeState& n) { return n.typeInterpolation.familyIndices.size(); });
    readParameterGroup(dir / "best_membership_logits.npy", engine, dims.K,
        [](NodeState& n, size_t j) -> double& { return n.membership.logits[j]; },
        [](const NodeState& n) { return n.membership.logits.size(); });
    readParameterGroup(dir / "best_n.npy", engine, 1,
        [](NodeState& n, size_t) -> double& { return n.n; },
        [](const NodeState&) { return size_t(1); });
    flow.saveBestState();
    engine.softN = false;
    // The trainer may have compressed the run to fit its deadline.
    std::ifstream summary(dir / "summary.json");
    std::string text((std::istreambuf_iterator<char>(summary)), std::istreambuf_iterator<char>());
    const size_t key = text.find("\"epochs\":");
    if (key != std::string::npos) epochs = std::atoi(text.c_str() + key + 9);
    return epochs;
}

TimingExportPre timingExportBeforeStep(const DifferentiableFlow& flow, int epoch)
{
    TimingExportPre pre;
    ExportPlan& exportPlan = plan();
    if (exportPlan.root.empty() || !exportPlan.points.count({flow.stageLabel, epoch}))
        return pre;

    pre.active = true;
    pre.dir = exportPlan.root + "/" + flow.stageLabel + "_e" + std::to_string(epoch);
    pre.beta1Power = flow.adam.beta1Power;
    pre.beta2Power = flow.adam.beta2Power;
    fs::create_directories(pre.dir);

    const Dims dims = dimsOf(*flow.engine);
    writeStatic(pre.dir, flow, dims);
    writeParameters(pre.dir, "param_", *flow.engine, dims,
                    [](const double& parameter) { return parameter; });
    // A parameter without an Adam slot has zero moments: Adam has not seen it.
    writeParameters(pre.dir, "adam_m_", *flow.engine, dims, [&](const double& parameter) {
        const Adam::Slot* slot = flow.adam.peekSlot(&parameter);
        return slot ? slot->firstMoment : 0.0;
    });
    writeParameters(pre.dir, "adam_v_", *flow.engine, dims, [&](const double& parameter) {
        const Adam::Slot* slot = flow.adam.peekSlot(&parameter);
        return slot ? slot->secondMoment : 0.0;
    });
    return pre;
}

void timingExportAfterStep(const DifferentiableFlow& flow, const TimingExportPre& pre,
                           int epoch)
{
    if (!pre.active) return;
    const TimingEngine& engine = *flow.engine;
    const Dims dims = dimsOf(engine);
    const fs::path dir = pre.dir;

    // optimizationStep leaves the soft forward values and gradients in place;
    // only the parameters moved, so all three can be read back here.
    writeForwardAndGradients(dir, engine, dims);
    writeParameters(dir, "post_", engine, dims, [](const double& parameter) { return parameter; });

    const ForwardResult& result = engine.result;
    writeMeta(dir, flow, dims, pre.beta1Power, pre.beta2Power, {
        {"epoch", double(epoch)},
        {"result_area", result.area},
        {"result_setup_tns", result.setupTNS}, {"result_setup_wns", result.setupWNS},
        {"result_hold_tns", result.holdTNS}, {"result_hold_wns", result.holdWNS},
        {"result_fanout_penalty", result.fanoutPenalty},
        {"setup_lse", engine.setupLse(engine.setupLseTau)},
        {"hold_lse", engine.holdLse(engine.holdLseTau)},
        {"objective", engine.objective()},
    });
    std::fprintf(stderr, "[EXPORT] wrote %s G=%zu P=%zu\n", pre.dir.c_str(), dims.G, dims.P);

    ExportPlan& exportPlan = plan();
    if (++exportPlan.written == exportPlan.points.size() && exportPlan.exitWhenDone)
    {
        std::fprintf(stderr, "[EXPORT] all %zu points written; exiting (TIMING_EXPORT_EXIT=1)\n",
                     exportPlan.written);
        std::fflush(stderr);
        std::_Exit(0);
    }
}
