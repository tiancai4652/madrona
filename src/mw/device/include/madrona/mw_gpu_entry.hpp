#pragma once

#include <madrona/taskgraph.hpp>
#include <madrona/memory.hpp>
#include <madrona/mw_gpu/host_print.hpp>
#include <madrona/mw_gpu/tracing.hpp>

namespace madrona {
namespace mwGPU {
namespace entryKernels {

template <typename ContextT, typename WorldT, typename ConfigT, typename InitT>
__launch_bounds__(madrona::consts::numMegakernelThreads, 1)
__global__ void initECS(HostAllocInit alloc_init, void *print_channel,
                        void **exported_columns, void *cfg)
{
    HostAllocator *host_alloc = mwGPU::getHostAllocator();
    new (host_alloc) HostAllocator(alloc_init);

    auto host_print = (HostPrint *)GPUImplConsts::get().hostPrintAddr;
    new (host_print) HostPrint(print_channel);

    TmpAllocator &tmp_alloc = TmpAllocator::get();
    new (&tmp_alloc) TmpAllocator();

#ifdef MADRONA_TRACING
    new (&DeviceTracing::get()) DeviceTracing();
#endif

    StateManager *state_mgr = mwGPU::getStateManager();
    new (state_mgr) StateManager(0);

    ECSRegistry ecs_registry(state_mgr, exported_columns);
    WorldT::registerTypes(ecs_registry, *(ConfigT *)cfg);
}

template <typename ContextT, typename WorldT, typename ConfigT, typename InitT>
__launch_bounds__(madrona::consts::numMegakernelThreads, 1)
__global__ void initWorlds(int32_t num_worlds,
                           const ConfigT *cfg,
                           const InitT *user_inits)
{
    int32_t world_idx = threadIdx.x + blockDim.x * blockIdx.x;

    if (world_idx >= num_worlds) {
        return;
    }

    WorldBase *world = TaskGraph::getWorld(world_idx);

    ContextT ctx = TaskGraph::makeContext<ContextT>(WorldID {
        world_idx,
    });

    new (world) WorldT(ctx, *cfg, user_inits[world_idx]);
}

template <typename ContextT, typename WorldT, typename ConfigT, typename InitT>
// initTasks is always launched with one thread by cuda_exec.cpp. Keep its
// compile-time launch contract consistent with that fixed launch shape instead
// of unnecessarily applying the 256-thread megakernel constraint.
__launch_bounds__(1, 1)
__global__ void initTasks(uint32_t num_taskgraphs, void *cfg)
{
#if MADRONA_MWGPU_INIT_TASKS_DIAG_STAGE == 1
    // Empty-kernel launch diagnostic: isolates CUDA launch metadata from the
    // task-graph setup and construction call graph.
    (void)num_taskgraphs;
    (void)cfg;
#elif MADRONA_MWGPU_INIT_TASKS_DIAG_STAGE == 2
    TaskGraphManager taskgraph_mgr(num_taskgraphs);
    WorldT::setupTasks(taskgraph_mgr, *(ConfigT *)cfg);
#elif MADRONA_MWGPU_INIT_TASKS_DIAG_STAGE == 3
    TaskGraphManager taskgraph_mgr(num_taskgraphs);
    taskgraph_mgr.constructGraphs();
    TmpAllocator::get().reset();
#else
    TaskGraphManager taskgraph_mgr(num_taskgraphs);
    WorldT::setupTasks(taskgraph_mgr, *(ConfigT *)cfg);
    taskgraph_mgr.constructGraphs();
    TmpAllocator::get().reset();
#endif
}

}

template <auto init_ecs, auto init_worlds, auto init_tasks>
struct MWGPUEntryInstantiate {};

template <typename ContextT, typename WorldT, typename ConfigT, typename InitT>
struct alignas(16) MWGPUEntry : MWGPUEntryInstantiate<
    entryKernels::initECS<ContextT, WorldT, ConfigT, InitT>,
    entryKernels::initWorlds<ContextT, WorldT, ConfigT, InitT>,
    entryKernels::initTasks<ContextT, WorldT, ConfigT, InitT>>
{};

}
}

// This macro forces MWGPUEntry to be instantiated, which in turn instantiates
// the entryKernels::* __global__ entry points. static_assert with a trivially
// true check leaves no side effects in the scope where this macro is called.
#define MADRONA_BUILD_MWGPU_ENTRY(ContextT, WorldT, ConfigT, InitT) \
    static_assert(alignof(::madrona::mwGPU::MWGPUEntry<ContextT, WorldT, \
        ConfigT, InitT>) == 16);
