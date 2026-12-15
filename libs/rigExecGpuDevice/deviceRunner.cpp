#include "rigExecGpuDevice/deviceRunner.h"

#include "rigExecGpuDevice/deviceKernels.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstring>
#include <deque>
#include <functional>
#include <future>
#include <map>
#include <mutex>
#include <thread>
#include <utility>

namespace rigExec {

namespace {

constexpr int32_t kZeroWord = 0;
constexpr uint32_t kPointBytes = 3 * sizeof(float);
constexpr uint32_t kUploadUsage =
    RigExecGpuBufferStorage | RigExecGpuBufferUploadTarget;
constexpr uint32_t kDownloadUsage =
    RigExecGpuBufferStorage | RigExecGpuBufferDownloadSource;
constexpr uint32_t kStatusUsage = RigExecGpuBufferStorage |
                                  RigExecGpuBufferUploadTarget |
                                  RigExecGpuBufferDownloadSource;

struct Storage {
    RigExecGpuBuffer buffer;
    uint64_t capacity = 0;
};

struct ChainBuffers {
    uint64_t layoutSerial = 0;
    uint32_t pointCount = 0;
    Storage ops, staticF, staticI, frame, base, out, status;
    uint64_t opsBytes = 0, staticFBytes = 0, staticIBytes = 0;
    // A chain that ends in a delta mush: its tables, the two point buffers
    // its passes write in turn, and the entering points of a frame that
    // carries them into a computation space.
    Storage mushI, mushF, smoothA, smoothB, carried;
    uint64_t mushIBytes = 0, mushFBytes = 0;
    uint64_t baseVersion = ~uint64_t(0);
};

struct SolveBuffers {
    uint64_t compiledRigSerial = 0;
    bool meshLoaded = false;
    Storage meshI, meshF, tickP, params, grid, head, state, out;
    std::vector<int32_t> meshInts;
    std::vector<float> meshFloats;
    uint64_t meshIBytes = 0, meshFBytes = 0;
    int32_t oEnds = 0, oColor = 0, oAnchor = 0, oTris = 0, oKind = 0;
    int32_t oRest = 0, oInv = 0, oPin = 0, oTether = 0;
    int32_t constraints = 0, colors = 0, triangles = 0;
};

RigExecGpuBinding
Bind(const Storage &storage, uint64_t bytes)
{
    RigExecGpuBinding b;
    b.buffer = storage.buffer;
    b.bytes = bytes;
    return b;
}

} // namespace

struct RigExecGpuDeviceRunner::Impl {
    RigExecGpuDeviceFactory factory = nullptr;
    std::unique_ptr<RigExecGpuDevice> device;
    RigExecGpuCapabilities caps;
    std::string description;
    std::string lastError;
    std::string mushError;
    RigExecGpuKernel deform;
    RigExecGpuKernel mush;
    RigExecGpuKernel xpbd;
    std::map<uint64_t, ChainBuffers> chains;
    std::map<uint64_t, SolveBuffers> solves;
    std::atomic<size_t> solveCount{0};
    RigExecGpuCommandList commands;
    std::vector<int32_t> statuses;
    std::vector<ChainBuffers *> used;
    std::vector<SolveBuffers *> usedSolves;
    std::vector<float> solveTicks, solveParams;
    std::vector<uint32_t> solveGrid, solveHead;
    RigExecClothGrid gridScratch;
    std::vector<uint64_t> cellScratch;

    std::mutex mutex;
    std::condition_variable wake;
    std::deque<std::function<void()>> tasks;
    bool stop = false;
    std::thread worker;

    void Loop()
    {
        for (;;) {
            std::function<void()> task;
            {
                std::unique_lock<std::mutex> lock(mutex);
                wake.wait(lock, [this] { return stop || !tasks.empty(); });
                if (stop && tasks.empty())
                    break;
                task = std::move(tasks.front());
                tasks.pop_front();
            }
            task();
        }
        chains.clear();
        solves.clear();
        device.reset();
    }

    template <class F> auto Post(F &&f) -> decltype(f())
    {
        using R = decltype(f());
        auto task =
            std::make_shared<std::packaged_task<R()>>(std::forward<F>(f));
        std::future<R> result = task->get_future();
        {
            std::lock_guard<std::mutex> lock(mutex);
            tasks.emplace_back([task] { (*task)(); });
        }
        wake.notify_one();
        return result.get();
    }

    void PostDetached(std::function<void()> f)
    {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stop)
                return;
            tasks.emplace_back(std::move(f));
        }
        wake.notify_one();
    }

    void Shutdown()
    {
        if (!worker.joinable())
            return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            stop = true;
        }
        wake.notify_one();
        worker.join();
    }

    bool Start(std::string *error)
    {
        device = factory(&description, error);
        if (!device)
            return false;
        caps = device->Capabilities();
        deform = device->RegisterKernel(RigExecGpuDeformProgramKernel(), error);
        if (!deform.IsValid()) {
            device.reset();
            return false;
        }
        mush = device->RegisterKernel(RigExecGpuDeltaMushKernel(), &mushError);
        std::string solveError;
        xpbd = device->RegisterKernel(RigExecGpuXpbdSolveKernel(), &solveError);
        return true;
    }

    bool Ensure(Storage *storage, uint64_t bytes, uint32_t usage)
    {
        const uint64_t want = std::max<uint64_t>(bytes, sizeof(int32_t));
        if (storage->buffer.IsValid() && storage->capacity >= want)
            return true;
        if (storage->buffer.IsValid())
            device->DestroyBuffer(storage->buffer);
        RigExecGpuBufferDesc desc;
        desc.bytes = want;
        desc.usage = usage;
        storage->buffer = device->CreateBuffer(desc, &lastError);
        storage->capacity = storage->buffer.IsValid() ? want : 0;
        return storage->buffer.IsValid();
    }

    void Drop(Storage *storage)
    {
        if (storage->buffer.IsValid())
            device->DestroyBuffer(storage->buffer);
        *storage = Storage();
    }

    void DropChain(ChainBuffers *b)
    {
        for (Storage *s : {&b->ops, &b->staticF, &b->staticI, &b->frame,
                           &b->base, &b->out, &b->status, &b->mushI, &b->mushF,
                           &b->smoothA, &b->smoothB, &b->carried})
            Drop(s);
        *b = ChainBuffers();
    }

    void DropSolve(SolveBuffers *b)
    {
        for (Storage *s : {&b->meshI, &b->meshF, &b->tickP, &b->params,
                           &b->grid, &b->head, &b->state, &b->out})
            Drop(s);
        *b = SolveBuffers();
    }

    void ReleaseOnWorker(uint64_t key)
    {
        const auto chain = chains.find(key);
        if (chain != chains.end()) {
            DropChain(&chain->second);
            chains.erase(chain);
        }
        const auto c = solves.find(key);
        if (c != solves.end()) {
            DropSolve(&c->second);
            solves.erase(c);
        }
    }

    bool PrepareChain(const RigExecGpuDeformJob &job, ChainBuffers *b)
    {
        const RigExecGpuDeformLayout &L = *job.frame->layout;
        const uint64_t pointBytes = uint64_t(L.pointCount) * kPointBytes;
        if (b->layoutSerial != L.serial || b->pointCount != L.pointCount ||
            !b->ops.buffer.IsValid()) {
            b->layoutSerial = L.serial;
            b->pointCount = L.pointCount;
            b->opsBytes = L.ops.size() * sizeof(int32_t);
            b->staticFBytes = L.staticF.size() * sizeof(float);
            b->staticIBytes = L.staticI.size() * sizeof(int32_t);
            b->baseVersion = ~uint64_t(0);
            if (!Ensure(&b->ops, b->opsBytes, kUploadUsage) ||
                !Ensure(&b->staticF, b->staticFBytes, kUploadUsage) ||
                !Ensure(&b->staticI, b->staticIBytes, kUploadUsage) ||
                !Ensure(&b->base, pointBytes, kUploadUsage) ||
                !Ensure(&b->out, pointBytes, kDownloadUsage) ||
                !Ensure(&b->status, sizeof(int32_t), kStatusUsage)) {
                DropChain(b);
                return false;
            }
            if (b->opsBytes)
                commands.Upload(b->ops.buffer, 0, L.ops.data(), b->opsBytes);
            if (b->staticFBytes)
                commands.Upload(b->staticF.buffer, 0, L.staticF.data(),
                                b->staticFBytes);
            if (b->staticIBytes)
                commands.Upload(b->staticI.buffer, 0, L.staticI.data(),
                                b->staticIBytes);
            b->mushIBytes = b->mushFBytes = 0;
            if (L.mush && !L.mush->passes.empty()) {
                const RigExecGpuDeltaMushLayout &M = *L.mush;
                b->mushIBytes = M.ints.size() * sizeof(int32_t);
                b->mushFBytes = M.floats.size() * sizeof(float);
                if (!Ensure(&b->mushI, b->mushIBytes, kUploadUsage) ||
                    !Ensure(&b->mushF, b->mushFBytes, kUploadUsage) ||
                    !Ensure(&b->smoothA, pointBytes, kDownloadUsage) ||
                    !Ensure(&b->smoothB, pointBytes, kDownloadUsage) ||
                    !Ensure(&b->carried, pointBytes, kDownloadUsage)) {
                    DropChain(b);
                    return false;
                }
                commands.Upload(b->mushI.buffer, 0, M.ints.data(),
                                b->mushIBytes);
                commands.Upload(b->mushF.buffer, 0, M.floats.data(),
                                b->mushFBytes);
            }
        }
        const uint64_t frameBytes = job.frame->frame.size() * sizeof(float);
        if (!Ensure(&b->frame, frameBytes, kUploadUsage)) {
            DropChain(b);
            return false;
        }
        if (frameBytes)
            commands.Upload(b->frame.buffer, 0, job.frame->frame.data(),
                            frameBytes);
        if (b->baseVersion != job.baseVersion && pointBytes) {
            commands.Upload(b->base.buffer, 0, job.base, pointBytes);
            b->baseVersion = job.baseVersion;
        }
        commands.Upload(b->status.buffer, 0, &kZeroWord, sizeof(kZeroWord));
        return true;
    }

    // The delta mush that ends a chain, on the program's output: its passes
    // in order, each reading the buffer the pass before it wrote and writing
    // the other of the two, between the two carry passes of a frame whose
    // mush runs in a computation space. Returns the buffer the last one
    // wrote.
    const Storage &DispatchMush(const RigExecGpuDeformFrame &frame,
                                const ChainBuffers &b, uint64_t pointBytes)
    {
        const RigExecGpuDeltaMushLayout &M = *frame.layout->mush;
        RigExecGpuBinding bindings[kRigExecGpuDeltaMushBindingCount];
        bindings[kRigExecGpuDeltaMushInts] = Bind(b.mushI, b.mushIBytes);
        bindings[kRigExecGpuDeltaMushFloats] = Bind(b.mushF, b.mushFBytes);
        RigExecGpuDeltaMushUniforms u = RigExecGpuDeformMushUniforms(frame);
        const float *maps = RigExecGpuDeformMushMaps(frame);
        const Storage *entering = &b.out, *source = &b.out;
        const auto run = [&](int32_t pass, const Storage &target) {
            u.pass = pass;
            bindings[kRigExecGpuDeltaMushEntering] =
                Bind(*entering, pointBytes);
            bindings[kRigExecGpuDeltaMushSource] = Bind(*source, pointBytes);
            bindings[kRigExecGpuDeltaMushTarget] = Bind(target, pointBytes);
            commands.Dispatch(mush, bindings, kRigExecGpuDeltaMushBindingCount,
                              &u, sizeof u, uint32_t(M.tables.pointCount));
            source = &target;
        };
        const auto other = [&]() -> const Storage & {
            return source == &b.smoothA ? b.smoothB : b.smoothA;
        };
        if (maps) {
            std::memcpy(u.map, maps, sizeof u.map);
            run(kRigExecGpuDeltaMushCarry, b.carried);
            entering = &b.carried;
        }
        for (const int32_t pass : M.passes)
            run(pass, other());
        if (maps) {
            std::memcpy(u.map, maps + 12, sizeof u.map);
            entering = &b.out;
            run(kRigExecGpuDeltaMushCarryBack, other());
        }
        return *source;
    }

    bool RunOnWorker(std::vector<RigExecGpuDeformJob> *jobs)
    {
        commands.Clear();
        statuses.assign(jobs->size(), 0);
        used.assign(jobs->size(), nullptr);
        for (size_t j = 0; j < jobs->size(); ++j) {
            RigExecGpuDeformJob &job = (*jobs)[j];
            job.ok = false;
            const RigExecGpuDeformFrame *f = job.frame;
            if (!f || !f->layout || !job.base || !job.out)
                continue;
            const bool mushes = RigExecGpuDeformMushApplies(*f);
            if (mushes && !mush.IsValid())
                continue;
            ChainBuffers &b = chains[job.chain];
            if (!PrepareChain(job, &b))
                continue;
            const RigExecGpuDeformLayout &L = *f->layout;
            const uint64_t pointBytes = uint64_t(L.pointCount) * kPointBytes;
            RigExecGpuBinding bindings[kRigExecGpuDeformBindingCount];
            bindings[kRigExecGpuDeformOps] = Bind(b.ops, b.opsBytes);
            bindings[kRigExecGpuDeformStaticF] =
                Bind(b.staticF, b.staticFBytes);
            bindings[kRigExecGpuDeformStaticI] =
                Bind(b.staticI, b.staticIBytes);
            bindings[kRigExecGpuDeformFrame] =
                Bind(b.frame, f->frame.size() * sizeof(float));
            bindings[kRigExecGpuDeformBase] = Bind(b.base, pointBytes);
            bindings[kRigExecGpuDeformOut] = Bind(b.out, pointBytes);
            bindings[kRigExecGpuDeformStatus] = Bind(b.status, sizeof(int32_t));
            RigExecGpuDeformUniforms u;
            u.pointCount = int32_t(L.pointCount);
            u.opCount = int32_t(L.OpCount());
            commands.Dispatch(deform, bindings, kRigExecGpuDeformBindingCount,
                              &u, sizeof u, L.pointCount);
            const Storage &result =
                mushes ? DispatchMush(*f, b, pointBytes) : b.out;
            if (pointBytes)
                commands.Download(result.buffer, 0, job.out, pointBytes);
            commands.Download(b.status.buffer, 0, &statuses[j],
                              sizeof(int32_t));
            used[j] = &b;
        }
        const RigExecGpuFence fence = device->Submit(commands, &lastError);
        commands.Clear();
        if (!fence.value || !device->Wait(fence, &lastError)) {
            for (ChainBuffers *b : used)
                if (b)
                    b->baseVersion = ~uint64_t(0);
            return false;
        }
        for (size_t j = 0; j < jobs->size(); ++j)
            if (used[j])
                (*jobs)[j].ok = statuses[j] == 0;
        return true;
    }

    void LoadSolveMesh(const RigExecGpuSolveJob &job, SolveBuffers *b)
    {
        const RigExecClothMesh &mesh = *job.mesh;
        const RigExecClothColliders &colliders = *job.colliders;
        std::vector<int32_t> &ints = b->meshInts;
        ints.clear();
        b->oEnds = 0;
        ints.insert(ints.end(), mesh.constraintEnds.begin(),
                    mesh.constraintEnds.end());
        b->oColor = int32_t(ints.size());
        for (const uint32_t start : mesh.colorStart)
            ints.push_back(int32_t(start));
        b->oAnchor = int32_t(ints.size());
        ints.insert(ints.end(), mesh.tetherAnchor.begin(),
                    mesh.tetherAnchor.end());
        b->oTris = int32_t(ints.size());
        ints.insert(ints.end(), colliders.triangles.begin(),
                    colliders.triangles.end());
        b->oKind = int32_t(ints.size());
        for (const uint8_t kind : mesh.constraintKind)
            ints.push_back(int32_t(kind));
        std::vector<float> &floats = b->meshFloats;
        floats.clear();
        b->oRest = 0;
        floats.insert(floats.end(), mesh.constraintRest.begin(),
                      mesh.constraintRest.end());
        b->oInv = int32_t(floats.size());
        floats.insert(floats.end(), mesh.inverseMass.begin(),
                      mesh.inverseMass.end());
        b->oPin = int32_t(floats.size());
        floats.insert(floats.end(), mesh.pin.begin(), mesh.pin.end());
        b->oTether = int32_t(floats.size());
        floats.insert(floats.end(), mesh.tetherRest.begin(),
                      mesh.tetherRest.end());
        b->meshIBytes = ints.size() * sizeof(int32_t);
        b->meshFBytes = floats.size() * sizeof(float);
        b->constraints = int32_t(mesh.constraintRest.size());
        b->colors = int32_t(mesh.ColorCount());
        b->triangles = int32_t(colliders.triangles.size() / 3);
        b->compiledRigSerial = job.compiledRigSerial;
        b->meshLoaded = false;
    }

    bool RunSolveOnWorker(std::vector<RigExecGpuSolveJob> *jobs)
    {
        if (!xpbd.IsValid())
            return false;
        commands.Clear();
        usedSolves.assign(jobs->size(), nullptr);
        size_t tickFloats = 0, paramFloats = 0, headWords = 0;
        for (const RigExecGpuSolveJob &job : *jobs) {
            if (!job.mesh || !job.ticks)
                continue;
            const size_t stride =
                3 * job.mesh->pointCount +
                3 * (job.colliders ? job.colliders->pointCount : 0);
            tickFloats += job.tickCount * stride;
            paramFloats += job.tickCount * 10;
            headWords += 4 * job.tickCount;
        }
        solveTicks.clear();
        solveParams.clear();
        solveHead.clear();
        solveGrid.clear();
        solveTicks.reserve(tickFloats);
        solveParams.reserve(paramFloats);
        solveHead.reserve(headWords);
        struct Ranges {
            size_t ticks = 0, params = 0, grid = 0, gridEnd = 0, head = 0;
        };
        std::vector<Ranges> ranges(jobs->size());
        for (size_t j = 0; j < jobs->size(); ++j) {
            RigExecGpuSolveJob &job = (*jobs)[j];
            job.ok = false;
            if (!job.mesh || !job.colliders || !job.ticks ||
                job.tickCount < 2 || !job.out || !job.mesh->valid ||
                !job.mesh->model.Empty())
                continue;
            const RigExecClothMesh &mesh = *job.mesh;
            const RigExecClothColliders &colliders = *job.colliders;
            const size_t n = mesh.pointCount, m = colliders.pointCount;
            SolveBuffers &b = solves[job.key];
            if (b.compiledRigSerial != job.compiledRigSerial ||
                !b.meshI.buffer.IsValid())
                LoadSolveMesh(job, &b);
            Ranges &r = ranges[j];
            r.ticks = solveTicks.size();
            r.params = solveParams.size();
            r.head = solveHead.size();
            for (size_t k = 0; k < job.tickCount; ++k) {
                const RigExecClothTick &tick = job.ticks[k];
                solveTicks.insert(solveTicks.end(), tick.entering,
                                  tick.entering + 3 * n);
                if (m && tick.colliders)
                    solveTicks.insert(solveTicks.end(), tick.colliders,
                                      tick.colliders + 3 * m);
                else
                    solveTicks.resize(solveTicks.size() + 3 * m, 0.0f);
                const RigExecClothParameters &p = tick.parameters;
                const float values[10] = {p.stretchCompliance, p.bendCompliance,
                                          p.gravity[0],        p.gravity[1],
                                          p.gravity[2],        p.damping,
                                          p.attract,           p.thickness,
                                          p.collisionDepth,    p.friction};
                solveParams.insert(solveParams.end(), values, values + 10);
            }
            r.grid = solveGrid.size();
            solveHead.resize(solveHead.size() + 4 * job.tickCount, 0u);
            const bool collide = m && !colliders.triangles.empty();
            for (size_t k = 1; collide && k < job.tickCount; ++k) {
                const RigExecClothParameters &p = job.ticks[k].parameters;
                RigExecBuildClothGrid(
                    colliders, job.ticks[k - 1].colliders,
                    job.ticks[k].colliders,
                    std::max(std::max(0.0f, p.thickness),
                             std::max(0.0f, p.collisionDepth)),
                    &gridScratch, &cellScratch);
                uint32_t *head = solveHead.data() + r.head + 4 * k;
                head[0] = uint32_t(solveGrid.size() - r.grid);
                solveGrid.insert(solveGrid.end(),
                                 gridScratch.bucketStart.begin(),
                                 gridScratch.bucketStart.end());
                head[1] = uint32_t(solveGrid.size() - r.grid);
                for (const int32_t tri : gridScratch.bucketTriangles)
                    solveGrid.push_back(uint32_t(tri));
                head[2] = gridScratch.bucketMask;
                const float cell = gridScratch.cellSize;
                std::memcpy(&head[3], &cell, sizeof(head[3]));
            }
            r.gridEnd = solveGrid.size();
            usedSolves[j] = &b;
        }
        for (size_t j = 0; j < jobs->size(); ++j) {
            SolveBuffers *pb = usedSolves[j];
            if (!pb)
                continue;
            SolveBuffers &b = *pb;
            RigExecGpuSolveJob &job = (*jobs)[j];
            const RigExecClothMesh &mesh = *job.mesh;
            const size_t n = mesh.pointCount, m = job.colliders->pointCount;
            const Ranges &r = ranges[j];
            const uint64_t tickBytes =
                job.tickCount * (3 * n + 3 * m) * sizeof(float);
            const uint64_t paramBytes = job.tickCount * 10 * sizeof(float);
            const uint64_t gridBytes = (r.gridEnd - r.grid) * sizeof(uint32_t);
            const uint64_t headBytes = 4 * job.tickCount * sizeof(uint32_t);
            const uint64_t stateBytes = (9 * n + size_t(b.constraints) + 3 * m +
                                         16 * size_t(b.triangles)) *
                                        sizeof(float);
            const uint64_t outBytes = 3 * n * sizeof(float);
            if (!b.meshLoaded) {
                if (!Ensure(&b.meshI, b.meshIBytes, kUploadUsage) ||
                    !Ensure(&b.meshF, b.meshFBytes, kUploadUsage)) {
                    usedSolves[j] = nullptr;
                    continue;
                }
            }
            if (!Ensure(&b.tickP, tickBytes, kUploadUsage) ||
                !Ensure(&b.params, paramBytes, kUploadUsage) ||
                !Ensure(&b.grid, gridBytes, kUploadUsage) ||
                !Ensure(&b.head, headBytes, kUploadUsage) ||
                !Ensure(&b.state, stateBytes, RigExecGpuBufferStorage) ||
                !Ensure(&b.out, outBytes, kDownloadUsage)) {
                usedSolves[j] = nullptr;
                continue;
            }
            if (!b.meshLoaded) {
                if (b.meshIBytes)
                    commands.Upload(b.meshI.buffer, 0, b.meshInts.data(),
                                    b.meshIBytes);
                if (b.meshFBytes)
                    commands.Upload(b.meshF.buffer, 0, b.meshFloats.data(),
                                    b.meshFBytes);
                b.meshLoaded = true;
            }
            if (tickBytes)
                commands.Upload(b.tickP.buffer, 0, solveTicks.data() + r.ticks,
                                tickBytes);
            commands.Upload(b.params.buffer, 0, solveParams.data() + r.params,
                            paramBytes);
            if (gridBytes)
                commands.Upload(b.grid.buffer, 0, solveGrid.data() + r.grid,
                                gridBytes);
            commands.Upload(b.head.buffer, 0, solveHead.data() + r.head,
                            headBytes);
            RigExecGpuBinding bindings[kRigExecGpuXpbdBindingCount];
            bindings[kRigExecGpuXpbdMeshI] = Bind(b.meshI, b.meshIBytes);
            bindings[kRigExecGpuXpbdMeshF] = Bind(b.meshF, b.meshFBytes);
            bindings[kRigExecGpuXpbdTickP] = Bind(b.tickP, tickBytes);
            bindings[kRigExecGpuXpbdParams] = Bind(b.params, paramBytes);
            bindings[kRigExecGpuXpbdGrid] = Bind(b.grid, gridBytes);
            bindings[kRigExecGpuXpbdHead] = Bind(b.head, headBytes);
            bindings[kRigExecGpuXpbdState] = Bind(b.state, stateBytes);
            bindings[kRigExecGpuXpbdOut] = Bind(b.out, outBytes);
            const RigExecClothSettings &settings = job.settings;
            const int substeps = std::max(
                1, std::min(settings.substeps, RigExecClothMaxSubsteps));
            const int iterations = std::max(
                1, std::min(settings.iterations, RigExecClothMaxIterations));
            const bool collide = m && !job.colliders->triangles.empty();
            RigExecGpuXpbdUniforms u;
            u.N = int32_t(n);
            u.M = int32_t(m);
            u.C = b.constraints;
            u.T = collide ? b.triangles : 0;
            u.tickCount = int32_t(job.tickCount);
            u.substeps = substeps;
            u.frameSeconds = float(job.frameSeconds);
            u.tetherSlack = settings.tetherSlack;
            u.oEnds = b.oEnds;
            u.oColor = b.oColor;
            u.oAnchor = b.oAnchor;
            u.oTris = b.oTris;
            u.oKind = b.oKind;
            u.oRest = b.oRest;
            u.oInv = b.oInv;
            u.oPin = b.oPin;
            u.oTether = b.oTether;
            const auto run = [&](size_t items) {
                commands.Dispatch(xpbd, bindings, kRigExecGpuXpbdBindingCount,
                                  &u, sizeof u, uint32_t(items));
            };
            u.pass = kRigExecGpuXpbdInit;
            run(n);
            const size_t colors = mesh.ColorCount();
            for (size_t k = 1; k < job.tickCount; ++k) {
                u.tick = int32_t(k);
                for (int sub = 1; sub <= substeps; ++sub) {
                    u.sub = sub;
                    if (collide) {
                        u.pass = kRigExecGpuXpbdCollider;
                        run(std::max(m, size_t(b.triangles)));
                    }
                    for (int it = 0; it < iterations; ++it) {
                        u.firstIteration = it == 0 ? 1 : 0;
                        u.lastIteration = it + 1 == iterations ? 1 : 0;
                        u.pass = kRigExecGpuXpbdColor;
                        for (size_t c = 0; c < colors; ++c) {
                            u.color = int32_t(c);
                            run(mesh.colorStart[c + 1] - mesh.colorStart[c]);
                        }
                        u.pass = kRigExecGpuXpbdParticle;
                        run(n);
                    }
                }
            }
            commands.Download(b.out.buffer, 0, job.out, outBytes);
        }
        const RigExecGpuFence fence = device->Submit(commands, &lastError);
        commands.Clear();
        if (!fence.value || !device->Wait(fence, &lastError)) {
            for (SolveBuffers *b : usedSolves)
                if (b)
                    b->meshLoaded = false;
            return false;
        }
        for (size_t j = 0; j < jobs->size(); ++j) {
            if (!usedSolves[j])
                continue;
            RigExecGpuSolveJob &job = (*jobs)[j];
            const size_t floats = 3 * job.mesh->pointCount;
            bool finite = true;
            for (size_t i = 0; i < floats && finite; ++i)
                finite = std::isfinite(job.out[i]);
            job.ok = finite;
            if (finite)
                ++solveCount;
        }
        return true;
    }
};

RigExecGpuDeviceRunner::RigExecGpuDeviceRunner(_Tag)
    : _impl(std::make_unique<Impl>())
{
}

RigExecGpuDeviceRunner::~RigExecGpuDeviceRunner()
{
    _impl->Shutdown();
}

std::unique_ptr<RigExecGpuDeviceRunner>
RigExecGpuDeviceRunner::Create(RigExecGpuDeviceFactory factory,
                               std::string *error)
{
    if (!factory) {
        if (error)
            *error = "no device factory";
        return nullptr;
    }
    auto runner = std::make_unique<RigExecGpuDeviceRunner>(_Tag(0));
    Impl *impl = runner->_impl.get();
    impl->factory = factory;
    impl->worker = std::thread([impl] { impl->Loop(); });
    std::string why;
    if (!impl->Post([impl, &why] { return impl->Start(&why); })) {
        if (error)
            *error = why;
        return nullptr;
    }
    return runner;
}

bool
RigExecGpuDeviceRunner::Run(std::vector<RigExecGpuDeformJob> *jobs)
{
    if (!jobs)
        return false;
    Impl *impl = _impl.get();
    return impl->Post([impl, jobs] { return impl->RunOnWorker(jobs); });
}

bool
RigExecGpuDeviceRunner::RunSolve(std::vector<RigExecGpuSolveJob> *jobs)
{
    if (!jobs)
        return false;
    Impl *impl = _impl.get();
    return impl->Post([impl, jobs] { return impl->RunSolveOnWorker(jobs); });
}

void
RigExecGpuDeviceRunner::Release(uint64_t key)
{
    Impl *impl = _impl.get();
    try {
        impl->PostDetached([impl, key] { impl->ReleaseOnWorker(key); });
    } catch (...) {
    }
}

bool
RigExecGpuDeviceRunner::HasSolve() const
{
    return _impl->xpbd.IsValid();
}

bool
RigExecGpuDeviceRunner::HasMush(std::string *why) const
{
    if (!_impl->mush.IsValid() && why)
        *why = _impl->mushError;
    return _impl->mush.IsValid();
}

size_t
RigExecGpuDeviceRunner::SolveCount() const
{
    return _impl->solveCount.load();
}

const std::string &
RigExecGpuDeviceRunner::Description() const
{
    return _impl->description;
}

RigExecGpuCapabilities
RigExecGpuDeviceRunner::Capabilities() const
{
    return _impl->caps;
}

std::string
RigExecGpuDeviceRunner::LastError()
{
    Impl *impl = _impl.get();
    return impl->Post([impl] { return impl->lastError; });
}

} // namespace rigExec
