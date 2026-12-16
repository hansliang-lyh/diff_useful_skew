#include "tree_edit.h"

#include <string>
#include <unordered_set>

bool isInserted(const Cell* cell) { return cell->name.rfind("NEW_BUF", 0) == 0; }

bool isChainLink(const Cell* cell)
{
    return cell->isBuffer() && cell->children.size() == 1;
}

void collectSpineChains(TimingEngine& eng, const SlackModel& model, Cell* parent,
                        std::vector<SpineChain>& out)
{
    out.clear();
    for (Cell* child : parent->children)
    {
        if (!isChainLink(child)) continue;
        const std::string& headType = static_cast<Buffer*>(child)->type;

        SpineChain chain;
        chain.head = child;
        Cell* cell = child;
        while (isChainLink(cell) && static_cast<Buffer*>(cell)->type == headType)
        {
            const CellType* type = eng.lib->findCellType(static_cast<Buffer*>(cell)->type);
            if (!type) break;
            if (isInserted(cell))
            {
                chain.newBufs.push_back(cell);
                chain.newArea += type->area();
                for (int corner = 0; corner < 2; corner++)
                    chain.newDelay[corner] +=
                        interpDelay(type->delays(Corner(corner)), 1.0, nullptr);
            }
            else
                chain.origs.push_back(cell);
            cell = cell->children[0];
        }
        chain.terminal = cell;
        chain.n = static_cast<int>(chain.newBufs.size());
        // n == 0 is an all-original chain: nothing may be pooled, so it cannot join a spine.
        if (chain.n == 0 || chain.terminal == nullptr) continue;
        collectSinks(chain.terminal, model, chain.sinks);
        out.push_back(std::move(chain));
    }
    // Longest first: the deepest chain sets the spine length.
    std::sort(out.begin(), out.end(),
              [](const SpineChain& l, const SpineChain& r) { return l.n > r.n; });
    if (static_cast<int>(out.size()) > SearchConfig::chainMergeMaxChains)
        out.resize(SearchConfig::chainMergeMaxChains);
}

bool spineBlockOutcome(const std::vector<SpineChain>& chains, unsigned sub, const CellType* spine,
                       SpineBlock& out)
{
    int depth = 0, totalNew = 0;
    double oldArea = 0.0;
    for (size_t i = 0; i < chains.size(); i++)
    {
        if (!(sub >> i & 1u)) continue;
        depth = std::max(depth, chains[i].n);
        totalNew += chains[i].n;
        oldArea += chains[i].newArea;
    }
    if (depth <= 0 || depth > kMaxSpineDepth) return false;
    if (totalNew <= depth) return false;    // nothing would be removed

    // Fanout of each spine level: the next level, plus every chain that taps off here.
    int fanout[kMaxSpineDepth];
    for (int level = 0; level < depth; level++) fanout[level] = level + 1 < depth ? 1 : 0;
    for (size_t i = 0; i < chains.size(); i++)
        if (sub >> i & 1u) fanout[chains[i].n - 1] += 1;
    for (int level = 0; level < depth; level++)
        if (fanout[level] > spine->maxFanout()) return false;

    double arrival[2][kMaxSpineDepth];
    double running[2] = {0.0, 0.0};
    for (int level = 0; level < depth; level++)
        for (int corner = 0; corner < 2; corner++)
        {
            running[corner] += interpDelay(spine->delays(Corner(corner)), fanout[level], nullptr);
            arrival[corner][level] = running[corner];
        }

    out.members = sub;
    out.spine = spine;
    out.depth = depth;
    out.areaSaved = oldArea - depth * spine->area();
    int member = 0;
    for (size_t i = 0; i < chains.size(); i++)
    {
        if (!(sub >> i & 1u)) continue;
        // The residue drives exactly one load before and after, so its delay cancels exactly;
        // only the pooled NEW_BUFs' delay is replaced by the spine's.
        for (int corner = 0; corner < 2; corner++)
            out.delta[corner][member] =
                arrival[corner][chains[i].n - 1] - chains[i].newDelay[corner];
        member++;
    }
    return true;
}

std::vector<Cell*> applySpineBlock(TimingEngine& eng, Cell* parent,
                                   const std::vector<SpineChain>& chains, const SpineBlock& block)
{
    std::vector<const SpineChain*> members;
    for (size_t i = 0; i < chains.size(); i++)
        if (block.members >> i & 1u) members.push_back(&chains[i]);

    std::vector<Cell*> pool;    // every pooled NEW_BUF; any `depth` of them can be the spine
    for (const SpineChain* chain : members)
        for (Cell* buffer : chain->newBufs) pool.push_back(buffer);

    std::vector<Cell*> spine(pool.begin(), pool.begin() + block.depth);
    std::vector<Cell*> surplus(pool.begin() + block.depth, pool.end());

    std::vector<Cell*>& siblings = parent->children;
    for (const SpineChain* chain : members)
        siblings.erase(std::remove(siblings.begin(), siblings.end(), chain->head), siblings.end());
    for (Cell* buffer : pool)
    { buffer->children.clear(); buffer->fanout = 0; buffer->parent = nullptr; }
    for (const SpineChain* chain : members)
        for (Cell* original : chain->origs)
        { original->children.clear(); original->fanout = 0; original->parent = nullptr; }

    parent->fanout = static_cast<int>(siblings.size());
    parent->addChild(spine[0]);
    for (size_t level = 0; level + 1 < spine.size(); level++)
        spine[level]->addChild(spine[level + 1]);

    for (const SpineChain* chain : members)
    {
        // Tap off this chain's own depth, then its originals in their original order, then the
        // terminal. Buffer count on parent -> terminal is unchanged (n + |origs| == chain length).
        Cell* at = spine[chain->n - 1];
        for (Cell* original : chain->origs) { at->addChild(original); at = original; }
        at->addChild(chain->terminal);
    }

    for (Cell* buffer : spine)
    {
        static_cast<Buffer*>(buffer)->type = block.spine->name;
        eng.tree->nameToType[buffer->name] = block.spine->name;
    }
    return surplus;
}

bool parentFanoutDelta(TimingEngine& eng, Cell* parent, int drop, const CellType* into,
                       double delta[2], double& areaDelta)
{
    delta[0] = delta[1] = 0.0;
    areaDelta = 0.0;
    if (!parent->isBuffer()) return into == nullptr;
    const CellType* was = eng.lib->findCellType(static_cast<Buffer*>(parent)->type);
    const CellType* now = into ? into : was;
    if (!was || !now) return false;

    int before = static_cast<int>(parent->children.size());
    int after = before - drop;
    if (now->maxFanout() < after) return false;
    for (int corner = 0; corner < 2; corner++)
        delta[corner] = interpDelay(now->delays(Corner(corner)), after, nullptr)
                      - interpDelay(was->delays(Corner(corner)), before, nullptr);
    areaDelta = was->area() - now->area();
    return true;
}

void collectSinks(Cell* root, const SlackModel& model, std::vector<int>& out)
{
    out.clear();
    std::vector<Cell*> stack{root};
    while (!stack.empty())
    {
        Cell* cell = stack.back(); stack.pop_back();
        if (cell->isDFF())
        {
            int slot = model.indexOf(cell);
            if (slot >= 0) out.push_back(slot);
            continue;
        }
        for (Cell* child : cell->children) stack.push_back(child);
    }
}

void dropCells(ClockTree& tree, const std::vector<Cell*>& dead)
{
    if (dead.empty()) return;
    std::unordered_set<Cell*> doomed(dead.begin(), dead.end());
    for (Cell* cell : dead)
    { tree.nameToCell.erase(cell->name); tree.nameToType.erase(cell->name); }
    tree.cells.erase(std::remove_if(tree.cells.begin(), tree.cells.end(),
                         [&](const std::unique_ptr<Cell>& cell)
                         { return doomed.count(cell.get()) != 0; }),
                     tree.cells.end());
}

void renumberInserted(ClockTree& tree)
{
    std::vector<Cell*> inserted;
    for (auto& cell : tree.cells)
        if (cell->isBuffer() && isInserted(cell.get())) inserted.push_back(cell.get());
    for (Cell* cell : inserted)
    { tree.nameToCell.erase(cell->name); tree.nameToType.erase(cell->name); }
    for (size_t index = 0; index < inserted.size(); index++)
        inserted[index]->name = "NEW_BUF_" + std::to_string(index);
    for (Cell* cell : inserted)
    {
        tree.nameToCell[cell->name] = cell;
        tree.nameToType[cell->name] = static_cast<Buffer*>(cell)->type;
    }
    tree.nextNewBuf = static_cast<int>(inserted.size());
}

namespace {
bool sameTypeGroup(const std::vector<SpineChain>& chains, unsigned sub)
{
    const std::string* type = nullptr;
    for (size_t i = 0; i < chains.size(); i++)
    {
        if (!(sub >> i & 1u)) continue;
        const std::string& mine = static_cast<Buffer*>(chains[i].head)->type;
        if (!type) type = &mine;
        else if (*type != mine) return false;
    }
    return true;
}

}   // namespace

// Every way to carve this parent's chains into disjoint spines, each spine over every library type.
// Chains left out of every block simply stay where they are. This is the exhaustive version of the
// subset search factorSharedChains approximates with "the k longest, plus each same-type family";
// at the measured maximum of 5 chains the whole lattice is 3^5 submask steps, so it is free.
void enumerateSpinePlans(const std::vector<SpineChain>& chains, TimingEngine& eng, std::vector<SpinePlan>& out)
{
    out.clear();
    const int count = static_cast<int>(chains.size());
    const unsigned full = (1u << count) - 1u;

    std::vector<std::vector<SpineBlock>> blockFor(full + 1);   // priced spines over exactly that subset
    for (unsigned sub = 1; sub <= full; sub++)
    {
        if (__builtin_popcount(sub) < 2) continue;
        if (SearchConfig::chainMergeSameTypeGroups && !sameTypeGroup(chains, sub)) continue;
        for (const CellType* spine : eng.bufLib)
        {
            SpineBlock block;
            if (spineBlockOutcome(chains, sub, spine, block)) blockFor[sub].push_back(block);
        }
    }

    // Grow plans by repeatedly claiming the lowest undecided chain: either leave it alone, or open
    // a new spine holding it and any set of the chains above it.
    std::vector<std::pair<unsigned, SpinePlan>> frontier{{0u, SpinePlan{}}};
    while (!frontier.empty())
    {
        unsigned used = frontier.back().first;
        SpinePlan plan = std::move(frontier.back().second);
        frontier.pop_back();
        if (used == full)
        {
            if (!plan.blocks.empty()) out.push_back(std::move(plan));
            continue;
        }
        const unsigned free = full & ~used;
        const unsigned lowest = free & (~free + 1u);

        frontier.push_back({used | lowest, plan});          // leave this chain alone
        for (unsigned sub = free; sub; sub = (sub - 1) & free)
        {
            if (!(sub & lowest) || __builtin_popcount(sub) < 2) continue;
            for (const SpineBlock& block : blockFor[sub])
            {
                SpinePlan grown = plan;
                grown.blocks.push_back(block);
                grown.drop += __builtin_popcount(sub) - 1;
                grown.areaSaved += block.areaSaved;
                frontier.push_back({used | sub, std::move(grown)});
            }
        }
    }
    // Best area first: the exact check below takes the first plan that clears the floor.
    std::sort(out.begin(), out.end(),
              [](const SpinePlan& a, const SpinePlan& b) { return a.areaSaved > b.areaSaved; });
}

