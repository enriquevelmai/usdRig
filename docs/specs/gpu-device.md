# GPU device

`RigExecGpuDevice` ([gpuDevice.h](../../libs/rigExec/api/gpuDevice.h)) is the
interface GPU-capable RigExec ops will run on. A host implements it on its
backend, the way it implements `RigExecTaskSystem` on its thread pool. It is
USD-free and names no graphics API. It has a CPU reference device, which
judges every backend, and a Vulkan device
([vulkanDevice.h](../../libs/rigExecGpuDevice/vulkanDevice.h)).

## Today's GPU path

A host registers the device runner with `RigExecGpuRegisterDeformRunner`
and `RigExecGpuRegisterSolveRunner`
([gpuRunner.h](../../libs/rigExecGpu/gpuRunner.h)); imaging and the Python
module do so at load. A build with `RIGEXEC_WITH_VULKAN` registers the
process's Vulkan device runner, started on its first job; a build without
it registers nothing, and every chain and solve runs on the CPU. A machine
with no Vulkan device gets the same CPU results: the runner refuses the
job and the op steps run at the boundary. Callers on any thread post work
to the runner's worker thread at a publication boundary and wait for the
result. A point chain is translated into one per-vertex program
([gpuDeformProgram.h](../../libs/rigExecMath/gpuDeformProgram.h)) whose
float CPU mirror judges the device. Points travel as interleaved x, y, z
floats. A delta mush that ends the chain is no entry of that program,
because it reads its neighbours and iterates: it is translated to the
passes the device runs on the program's output
([gpuDeltaMushProgram.h](../../libs/rigExecMath/gpuDeltaMushProgram.h)),
which have their own float judge.

`RIGEXEC_GPU_DEFORM` (`readback`, or `shader` for a consumer that draws
the program) is opt-in and changes no chain's build: every chain compiles
as with the mode off. A chain then runs on the device only when it is an op
chain whose members are all Range skins,
layered skins that skin the points entering them or the chain's base
(`inputs:useBaseInput`), blend shapes of
sparse targets with activations fixed at Build, and matrices blended by a
sphere weight the program measures (below), with or without one delta
mush as its last member, and no step outside the chain reads its points.
Its head runs in the graph; its range steps wait for the publication
boundary, where the device runs the program and then the delta mush's
passes, or the same op steps run on the CPU when no device is registered,
the device refuses the job or a member does not translate. With `shader`
a chain is published as its program in place of its points, except a chain
that ends in a delta mush, which the device runs and reads back as with
`readback`: the two kinds of chain stand side by side in one rig. Every other
chain runs its op steps on the CPU, bit for bit as with the mode off: a
chain holding any other Matrix, a Wire or another mover, a skin
whose layout can move, a layered skin that
carries the entering points by a transform, a blend with dense or phased
targets, live activations or a `surfaceFrame` delta space, and a delta mush
that is followed by another mover. A delta mush under a computation map or
framed by a provider (`rigExec:frame`) is carried to that space and back by
one pass each side of its own.
`RIGEXEC_GPU_DEFORM_STATS=1` prints one `GPUSTATS cpu` line at Build for
each such chain, with the first mover that keeps it there and why.

A mesh too small to be cut into vertex groups is a chain of one group and
runs on the device like any other. A blend in such a chain is looked up each frame, so its activations
count as live and keep the chain on the CPU.

A layered skin of the base is the same skin entry with one field set: it
skins the point that entered the chain, and its mask blends the result into
the point the movers before it made.

A sphere weight whose `rigExec:weightTarget` reads the points of the chain
it feeds, at a mover of that chain or `preceding`, is an entry of the
program where every mover it weighs there is a matrix: the soft modification
of [the concept page](../concepts/soft-modification.md). The entry measures
the distance from the point as it stands to the sphere's centre, applies the
falloff and keeps the weight for the matrices after it, `linear` or
`radial`. The centre, its frame, the scales, the falloff's range and the
strength are frame floats, so a sphere that moves builds no layout; the
falloff's samples are layout. The weight's step and the head of the matrix
that reads it wait for the boundary with the range steps. The program keeps
one weight at a time: a chain that measures another while the first still has
movers to weigh stays on the CPU, and so does one whose weight is a plane, a
curve or a combination, has samples that can move, or is read outside the
chain, with the reason in the `GPUSTATS cpu` line. While the weights are
published for display, the float judge measures them at the boundary, since
no device returns them.

A member that is taken can still fail to translate, and its chain then
runs on the CPU for that frame: a layered skin whose mask meets a mover
envelope that is not full strength, since a program entry holds one
envelope; a delta mush with `frameTransport = corner`, whose per-corner
angle weights no vertex frame holds; and any member the CPU op itself would refuse, which the
op then reports. The stats print a `GPUSTATS refused` line for it, with the
mover and the reason.

A chain that ends in a delta mush is never drawn as a program: with
`shader` its points come back from the device and reach Storm as points,
with the extent, normals and every other derived step computed from them as
with `readback`, and what the device does not take of it runs on the CPU,
bit for bit as with the mode off. The readback is not what an edit pays
for: the device run and its download take about 3 ms of an edit's 30 to 50.

### Why Storm does not run the passes

Each pass reads what the pass before it wrote at a vertex's neighbours.
OpenUSD 26.08 gives a scene index plug-in no way to say that to Storm; the
lines below are under `pxr/imaging`.

- **Chained ExtComputations.** A GPU computation's computation input binds
  the upstream computation's scene-input range, not its output
  (`hdSt/extCompGpuComputation.cpp:339-352`, `GetInputRange`); an
  `HdStExtComputation` holds no output range (`hdSt/extComputation.h:46-56`),
  and its Sync uploads scene inputs only (`hdSt/extComputation.cpp:93`,
  `114-121`). A computation's outputs are the primvars of one rprim's
  vertex range (`hdSt/mesh.cpp:1980`), a primvar has one source
  computation (`hdSt/extCompGpuComputation.cpp:393-399`), and a kernel is
  bound to its own outputs and its input ranges
  (`hdSt/extCompGpuComputation.cpp:216-248`), never to another
  computation's primvar. Every ExtComputation goes into queue zero
  (`hdSt/extCompGpuComputation.cpp:432-435`), and nothing synchronises two
  computations of one queue (`hdSt/resourceRegistry.h:83-85`). A
  computation is dispatched once per commit, when its primvar is dirty
  (`hdSt/extCompGpuComputation.cpp:421`, `273`).
- **One computation that loops.** The generated `main` calls `compute`
  once per invocation (`hdSt/codeGen.cpp:2741-2744`) and a kernel may read
  any element of its inputs and of its own outputs (`HdGet_<name>(int)`,
  `hdSt/codeGen.cpp:2683-2723`, `3693`), so a kernel can gather. What it
  reads of its outputs is what the commit before left there: the range is
  reserved, never uploaded (`hdSt/extCompGpuPrimvarBufferSource.cpp:48-53`).
  Invocations of one dispatch are unordered, so a pass cannot follow a
  pass, except inside one workgroup, which `barrier()` orders: a dispatch
  count of 64 is one workgroup (`hdSt/codeGen.cpp:3382`), whose 64 threads
  would each walk a 64th of the points a hundred times. That is 64 of the
  GPU's threads for the whole mush, on buffers the generated code does not
  declare `coherent`, so one invocation's writes are not promised to the
  others. It was not built. A mush whose result is a function of the
  inputs alone needs every vertex within `iterations` edges of a vertex,
  which at 100 iterations is the mesh.
- **Sharing the device's buffer.** HgiGL creates every buffer itself
  (`hgiGL/buffer.cpp:21`); `HgiBufferDesc` names no external memory
  (`hgi/buffer.h:55-59`), and `GL_EXT_memory_object` is used only to
  present a Vulkan image (`hgiInterop/vulkan.cpp:283-315`). The points of
  a mesh reach Storm as a `VtValue` (`hdSt/mesh.cpp:1465-1473`), and a
  buffer resource given another handle loses it at the next reallocation
  (`hdSt/vboMemoryManager.cpp:402`). HgiVulkan creates its own instance and
  device (`hgiVulkan/hgi.cpp:44-45`) and its buffers carry no export
  (`hgiVulkan/buffer.cpp:34-39`, `71`); the install is built without it
  (`PXR_ENABLE_VULKAN_SUPPORT=OFF`). A scene index plug-in is handed no Hgi
  either (`hd/sceneIndexPlugin.h:122-125`).
- **Adding the passes as Storm computations.**
  `HdStResourceRegistry::AddComputation` is public
  (`hdSt/resourceRegistry.h:315-317`) and takes a mesh's vertex range, the way the smooth normals read the points of the
  range they write (`hdSt/smoothNormals.cpp:262-264`). Only the mesh's Sync
  calls it (`hdSt/mesh.cpp:1729-1737`, `1980`); `HdStMesh` and
  `HdStRenderDelegate` are final (`hdSt/mesh.h:39`,
  `hdSt/renderDelegate.h:36`) and the delegate makes its meshes by type
  (`hdSt/renderDelegate.cpp:418-419`). A task's Prepare runs between Sync
  and commit (`hd/engine.cpp:105`, `133`, `150`) and could add them, but
  the tasks that run are the ones the application names, and for Storm
  that list is fixed (`hdx/taskControllerSceneIndex.cpp:1261-1301`); a task
  prim in the scene is inserted and never synced
  (`hd/renderIndex.cpp:1629-1673`). A render delegate that wraps Storm's
  cannot hand out the inner mesh's draw items (`hd/rprim.h:126-128`), and
  Storm's render passes cast the index's delegate to their own
  (`hdSt/renderPass.cpp:82-83`).

So the passes stay on the engine's device. Drawing a mush chain as one
per-vertex program needs a mush that is one pass over its inputs, a direct
delta mush, which is a different deformer with its own precomputed tables
and its own error.

## The contract

- **One owning thread.** A device belongs to the thread that created it.
  Every member but `Capabilities` runs on that thread; the reference device
  refuses calls from any other. The device runner's worker thread is that
  owner.
- **Command lists carry work across threads.** Op bodies never call a
  device. A worker records uploads, dispatches and downloads into a
  `RigExecGpuCommandList`, which is plain data, and hands it to the owning
  thread through the host's queue. No op body takes a lock for this. The
  owning thread submits the list and publishes the downloaded values once
  the fence completes.
- **Kernels by handle.** A kernel is registered once with its binding
  signature (count and read/write access per binding), its uniform block
  size, its workgroup size, and code per backend. Dispatch names the
  returned handle. The debug name only appears in errors.
- **Untyped buffers, byte-range bindings.** A buffer is bytes with a usage
  mask. A binding is a buffer, an offset and a size, and the offset is a
  multiple of `bindingOffsetAlignment`, at most 256 on every backend.
- **All or nothing.** `Submit` checks every command first. A dispatch is
  refused when its bindings or uniform size differ from the kernel's, when
  a range leaves its buffer or misses the alignment, or when two of its
  ranges overlap and either is written. A refused list runs nothing.
  Commands run in list order, and each sees the writes before it.
- **Fences.** Each submission returns a fence. Download destinations are
  written by the time it completes. A destroyed buffer's storage lives until
  every submission that names it completes. Its handle carries a generation,
  so a stale handle is refused after its slot is reused.

## Column layout

The interface knows no element type, stride or vector width, so it fixes no
layout. Today's interleaved points are the deform job's own format; the
interface does not carry them over. The store's float SoA column arenas
(step 8) bind as they lie. An arena is one buffer, and each column is a
binding at its own offset: a column of 4 KiB or more starts on 256 bytes.
A small-channel block is 256-aligned and bound once, with its columns'
offsets passed in the uniform block. Moving an output to the device is
then one upload per changed column, with no repacking.

The worked kernel shows the shape. MatrixDeform as a device kernel
([matrixDeformDevice.h](../../libs/rigExecOps/deform/matrixDeformDevice.h))
reads x, y and z from three columns and the weights from a fourth, writes
three output columns, and takes the transform in its uniform block.

## The CPU reference device

`RigExecCreateCpuReferenceGpuDevice` implements the interface in plain C++.
Buffers are 256-aligned host memory. A dispatch runs the kernel's host
function workgroup by workgroup in index order, and `Submit` completes
before it returns. It reports the strictest limits a backend may have:
256-byte binding offsets and a 128-byte uniform block, which is Vulkan's
guaranteed push-constant size.

A kernel's host code calls the shared CPU kernel, so the reference device's
answer is the CPU op's answer. `testRigExecGpuDevice` runs MatrixDeform
through the device and compares it bit for bit with the op's matrix kernel
(`ApplyMatrixKernelRange`). It covers painted, uniform and full weights,
two chained dispatches in one submission, four workgroup sizes, and a list
recorded on a worker thread and submitted by the owner. It also checks that
each malformed submission is refused before anything runs. The test links
no OpenUSD library, so CI without a GPU runs the whole path.

## The Vulkan device

`RigExecCreateVulkanGpuDevice` lives in `rigExecGpuDevice`, a static
library that links no OpenUSD library. It loads the
Vulkan loader at run time (`vulkan-1.dll`, `libvulkan.so.1`), so a
machine without one gets a null device and the reason, never a load
failure. It picks a discrete GPU first, then an integrated, virtual or CPU
device (lavapipe), with one compute queue.

- **Build.** `RIGEXEC_WITH_VULKAN` defaults to ON when CMake finds the
  Vulkan headers and `glslc`, and OFF otherwise; with it OFF the device
  answers "built without Vulkan" and every other target builds as before.
  The kernels are GLSL under
  [libs/rigExecGpuDevice/shaders](../../libs/rigExecGpuDevice/shaders),
  compiled to SPIR-V by `glslc` at build time. No SPIR-V is checked in.
- **Thread.** The device keeps the reference device's rule: it belongs to
  the thread that created it. `RigExecGpuDeviceRunner`
  ([deviceRunner.h](../../libs/rigExecGpuDevice/deviceRunner.h)) owns a
  worker thread that creates a device from a factory and runs deform jobs
  (`RigExecGpuDeformJob`) and solves (`RigExecGpuSolveJob`)
  there; callers wait on
  a queue at the publication boundary. No lock is taken inside a kernel or
  a command.
- **Mapping.** A buffer is device-local memory, zeroed by the next
  submission. A submission is one command buffer with a full compute and
  transfer barrier between commands; uploads and downloads go through a
  host-visible staging buffer, and downloads are copied out when `Wait` or
  `IsComplete` sees the fence. A dispatch's uniform block is its push
  constants, followed by the invocation count as one `uint`, so the
  uniform limit is the device's push-constant size less four bytes. The
  workgroup size is specialization constant 0. An empty binding binds a
  device-owned dummy range.
- **Kernels.** The deform program kernel runs
  [gpuDeformProgram.h](../../libs/rigExecMath/gpuDeformProgram.h) from the
  same GLSL body the Storm ExtComputation compiles
  (`gpuDeformBody.glsl`, embedded into `rigExecGpu` as text at
  configure time). Its host code is the program's float CPU judge, so the
  same runner also runs on the reference device. The delta mush kernel
  (`deltaMush.comp`, `RigExecGpuDeltaMushKernel`) runs one pass per
  dispatch, each writing one point per thread from what the pass before it
  wrote. The layout lists the passes in order, and the runner dispatches
  that list, swapping two point buffers, with the points that entered the
  mush bound to every pass: today `iterations` smoothing passes, the first
  reading the program's output, then one reconstruct pass, between two that
  carry the points where the mush has a computation space. Its
  tables are uploaded once per layout: the smoothing table as rows of
  neighbours and weights, with a pinned vertex's row empty; per vertex the
  step times its smooth weight and the reciprocal of its weight sum; the
  terms of its posed normal as rows of vertex triples, so the normal is
  gathered by the vertex and never scattered into its neighbours; the
  vertex whose edge gives its tangent; the rest detail already projected on
  the rest frame; and the envelope. The displacement, and an envelope that is
  one weight everywhere, are frame floats. The
  reconstruct pass builds the posed frame with the CPU kernel's guards, a
  normal or a tangent that does not normalise and an edge collapsed onto
  the normal, and a vertex that fails one, or whose result is not finite,
  keeps its entering position. Its host code is the passes' float judge,
  so it runs on the reference device too. A solve job
  (`RigExecGpuSolveJob`) keeps its particle state on the device between
  ticks and runs an ordered sequence of passes, one dispatch each: the
  XPBD constraint solve in `xpbdSolve.glsl`
  (`RigExecGpuXpbdSolveKernel`), the same passes in the same order as the
  cloth mover's CPU solve. It has no host code, so it runs on the Vulkan
  device only.
  MatrixDeform has SPIR-V too and needs `shaderFloat64` for its double
  uniform block.

### Precision

The Vulkan build of the deform body declares its accumulators `precise`,
which forbids fusing a multiply and an add. Vulkan rounds a float add,
subtract and multiply correctly, so ops made only of those agree with
their CPU code bit for bit:

| Kernel | Against | Result |
| --- | --- | --- |
| MatrixDeform | reference device (the op's SSE kernel) | bit-identical |
| Deform program: Matrix, SkinLinear, Blend, Wire | float judge | bit-identical |
| Deform program: MatrixRadial, SkinDualQuat | float judge | tolerance (sin, cos, sqrt, divide are not correctly rounded) |
| Delta mush: smoothing passes, `rest` and `simple` | float judge | bit-identical |
| Delta mush: smoothing passes, `lengthWeighted` | float judge | tolerance (sqrt, divide) |
| Delta mush: smoothing passes under an inward or outward constraint | float judge | tolerance (sqrt and divide in the vertex normal) |
| Delta mush: reconstruct pass | float judge | tolerance (sqrt and divide in the frame); bit-identical where no detail is restored |
| XPBD solve | `RigExecSolveCloth` | float rounding (divide, sqrt, pow) |

A delta mush chain read back under `shader` is the `readback` job: the
same rows, the same bits. The float judge itself agrees with the CPU op
chain to a tolerance, not to the bit, because the op kernels compute some
steps in double. The delta
mush judge multiplies by the stored reciprocal of a vertex's weight sum
where the CPU kernel divides, so it agrees with that kernel to a tolerance
too, and to the bit at every vertex the kernel keeps at its entering
position.
`testRigExecGpuVulkan` checks the table above on a real device, and the
runner's results on the reference device bit for bit; it holds the delta
mush judge to the CPU kernel over the three smoothings, vertex and
triangle frames, pinned and free borders, painted smooth weights and
envelopes, constrained steps, and triangles degenerate at rest and when
posed.
`testRigExecGpuDeform`
and `testRigExecGpuCloth` hold the registered runner to the CPU op chain
and the CPU cloth solve. With no Vulkan device each runs its CPU checks.

## What moves at step 11

- CUDA follows the Vulkan device. It takes PTX through
  `RigExecGpuKernelCode` and is judged against the reference device.
- Ops gain device lowering on their descriptors. An op that can run on the
  device names its kernel, and compile registers it once and records
  dispatches into the program's command lists.
- Device outputs are store columns. The USD adapter interleaves them for
  Storm as it does host columns.

## Open questions

- Where the host's queue lives. The device runner has its own; with several
  ops recording lists, one queue per evaluator or one per device decides
  how submissions from one frame are merged.
- Whether downloads stay explicit. On unified-memory devices a mapped
  buffer could replace the copy; the interface would then need a map call
  with the same fence rule.
- Uniform blocks over 128 bytes, such as skin palettes. These become
  storage bindings, not uniforms, so the limit stays Vulkan's guaranteed
  push-constant size.
- Asynchronous submission. A backend can complete fences after `Submit`
  returns. How evaluation overlaps host work with device work, and where
  it waits, is a scheduling decision that is still open.
