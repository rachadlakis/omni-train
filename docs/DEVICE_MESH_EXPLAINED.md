# Device Meshes, Explained

How distributed training decides **which GPUs talk to which**, from zero to a full 5D layout.

This guide is for anyone who has run `torchrun` and wondered what `dp`, `tp`, `pp`, `cp` and `ep`
actually do to the GPUs, or why `[dp, pp, cp, tp]` is written in that order. No prior knowledge of
meshes is needed. Every idea comes with a picture, and the last part maps it all onto omni-train's
`strategy: 5d` code.

> Short companion: [PARALLELISM_MESH_ZOO.md](PARALLELISM_MESH_ZOO.md) (notes on Edward Yang's post,
> one paragraph per parallelism). This guide is the long, slow version with drawings.

---

## Contents

1. [The 30-second version](#1-the-30-second-version)
2. [Words you need](#2-words-you-need)
3. [The five ways GPUs talk](#3-the-five-ways-gpus-talk)
4. [Why one big group is not enough](#4-why-one-big-group-is-not-enough)
5. [The mesh: reshape the ranks into a grid](#5-the-mesh-reshape-the-ranks-into-a-grid)
6. [From an axis to process groups](#6-from-an-axis-to-process-groups)
7. [Axis order is about wires](#7-axis-order-is-about-wires)
8. [Meet the axes](#8-meet-the-axes)
9. [Building a real mesh, one problem at a time](#9-building-a-real-mesh-one-problem-at-a-time)
10. [Three tricks: multiplex, flatten, split](#10-three-tricks-multiplex-flatten-split)
11. [One training step, axis by axis](#11-one-training-step-axis-by-axis)
12. [Writing it in code](#12-writing-it-in-code)
13. [The mesh in omni-train](#13-the-mesh-in-omni-train)
14. [Mistakes that hang or silently break training](#14-mistakes-that-hang-or-silently-break-training)
15. [Cheat sheet](#15-cheat-sheet)
16. [Further reading](#16-further-reading)

---

## 1. The 30-second version

- When you launch N GPUs, each one runs a copy of your program and gets a number: its **rank**
  (0 … N−1). That's a flat list.
- A **device mesh** reshapes that list into a grid (2D, 3D, …) and **names each axis** after a kind
  of parallelism: `("dp", "tp")`, `("dp", "pp", "cp", "tp")`, …
- Every rank now has one **coordinate per axis**, e.g. rank 5 = `(dp=1, tp=1)`.
- For each axis, the GPUs that share every other coordinate form a **process group**. Those are the
  GPUs that must talk to each other for that kind of parallelism.
- The order of the axes decides **which wires** each axis uses. The axis that talks the most goes
  last (innermost), so its GPUs sit next to each other on the fast in-node link.

That's all a mesh is. The rest of this guide is the why and the how.

---

## 2. Words you need

| Word                            | Meaning                                                       | Example                           |
| ------------------------------- | ------------------------------------------------------------- | --------------------------------- |
| **rank**                  | A process's id among all processes. One process per GPU.      | `0 … 15` on 16 GPUs            |
| **world size**            | How many processes in total                                   | `16`                            |
| **node**                  | One machine. Usually 8 GPUs                                   | `node 0` holds ranks 0–7       |
| **local rank**            | The GPU index inside its node                                 | rank 13 is local rank 5 on node 1 |
| **process group**         | A subset of ranks that run collectives together               | `{0, 1, 2, 3}`                  |
| **collective**            | One communication call every member of a group makes together | all-reduce                        |
| **shard**                 | A piece of a tensor that only some ranks hold                 | a quarter of a weight matrix      |
| **replica**               | A full copy held by several ranks                             | the whole model on every DP rank  |
| **mesh axis / dimension** | One named direction of the grid                               | `"tp"`                          |

`torchrun` sets `RANK`, `LOCAL_RANK` and `WORLD_SIZE` as environment variables before your Python
code starts. Everything else (groups, mesh) your program builds itself.

---

## 3. The five ways GPUs talk

Every parallelism is built from a handful of communication patterns. Learn these five and every
diagram later will make sense.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/03_collectives.svg">
  <img alt="The five collectives: all-reduce, all-gather, reduce-scatter, all-to-all, send/recv" src="images/mesh/03_collectives.svg" width="100%">
</picture>

| Collective               | In one line                                                       | Typical user                       |
| ------------------------ | ----------------------------------------------------------------- | ---------------------------------- |
| **all-reduce**     | Everyone sends its tensor, everyone gets the sum                  | DP gradient sync, TP layer outputs |
| **all-gather**     | Everyone sends its piece, everyone gets all pieces glued together | FSDP before using a layer, SP, CP  |
| **reduce-scatter** | Sum everything, but each rank keeps only its own slice of the sum | FSDP / ZeRO gradients              |
| **all-to-all**     | Each rank sends a different piece to every other rank             | MoE token routing (EP), Ulysses    |
| **send / recv**    | Point to point, one rank to one other rank                        | Pipeline stages, ring attention    |

Two facts worth remembering:

- **all-reduce = reduce-scatter + all-gather.** That's exactly why FSDP costs about the same
  bandwidth as plain DP: it does the same work, split into two halves at different times.
- **Cost grows with the slowest link in the group**, not the fastest. One GPU on another machine
  makes the whole group as slow as the network cable. Keep that in mind for section 7.

---

## 4. Why one big group is not enough

With plain **data parallelism** (DDP), the picture is simple: every GPU holds the whole model, sees
a different part of the batch, and at the end of the step all GPUs all-reduce their gradients.
One group, `{0, 1, …, N−1}`, is enough.

Now say the model is too big for one GPU, so you also split each layer across 4 GPUs (**tensor
parallelism**). On 8 GPUs that gives 2 model copies of 4 GPUs each. Suddenly there are two
different conversations:

- inside each copy, the 4 GPUs combine their partial layer outputs **every layer**: `{0,1,2,3}` and
  `{4,5,6,7}`;
- across copies, the GPUs holding the **same slice** average their gradients **once per step**:
  `{0,4}`, `{1,5}`, `{2,6}`, `{3,7}`.

Add pipeline stages, sequence splitting and experts and you need a dozen families of groups, each
with exactly the right members. Writing those lists by hand is how hangs and wrong gradients are
born. The mesh is the tool that generates all of them from one line.

---

## 5. The mesh: reshape the ranks into a grid

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/01_ranks_to_grid.svg">
  <img alt="Eight ranks reshaped into a 2 by 4 grid with axes dp and tp" src="images/mesh/01_ranks_to_grid.svg" width="100%">
</picture>

Take the 8 ranks, `reshape(2, 4)`, and name the axes `("dp", "tp")`. That's a device mesh.

Each rank now has coordinates. The **last axis changes fastest**, exactly like a NumPy/PyTorch
reshape (row-major order):

```
rank = dp × 4 + tp                                  # 2 axes
rank = ((dp × PP + pp) × CP + cp) × TP + tp         # 4 axes, omni-train's [dp, pp, cp, tp]
```

| rank | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
| ---- | - | - | - | - | - | - | - | - |
| dp   | 0 | 0 | 0 | 0 | 1 | 1 | 1 | 1 |
| tp   | 0 | 1 | 2 | 3 | 0 | 1 | 2 | 3 |

Two rules always hold:

1. **The product of the axis sizes equals the number of GPUs.** `2 × 4 = 8`. If it doesn't, there is
   no grid.
2. **Every program builds the same mesh.** All ranks run the same code, so they all compute the
   same grid and agree on who is in which group, without sending any messages.

The mesh itself moves no data. It is bookkeeping: a lookup table from coordinates to ranks.

---

## 6. From an axis to process groups

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/02_rows_and_columns.svg">
  <img alt="Rows of the grid are TP groups, columns are DP groups" src="images/mesh/02_rows_and_columns.svg" width="100%">
</picture>

> **Rule:** for an axis `a`, a group is the set of ranks whose coordinates are equal on every axis
> **except** `a`.

In the 2 × 4 grid:

- Fix `dp`, walk along `tp` → the **rows** → TP groups `{0,1,2,3}` and `{4,5,6,7}`.
- Fix `tp`, walk along `dp` → the **columns** → DP groups `{0,4}`, `{1,5}`, `{2,6}`, `{3,7}`.

Some handy counts:

- The groups of one axis **don't overlap and cover every rank**. Each rank is in exactly one group
  per axis.
- Number of groups on axis `a` = `world_size / size(a)`. Here: 8 / 4 = 2 TP groups, 8 / 2 = 4 DP groups.
- When code says "all-reduce over `tp`", every TP group runs its own all-reduce **at the same time**,
  on its own data. Rank 0 only ever hears from ranks 1, 2, 3.

The same rule works for any number of axes. In 3D, a group is a line through the cube parallel to
one axis; in 4D, the same, you just can't draw it.

---

## 7. Axis order is about wires

Inside one machine, GPUs are connected by **NVLink**: very fast. Between machines, traffic goes
through network cards (**InfiniBand** or RoCE): roughly an order of magnitude slower per GPU.

| Link                          | Rough bandwidth per GPU              | Where                        |
| ----------------------------- | ------------------------------------ | ---------------------------- |
| NVLink (H100 SXM)             | ~900 GB/s (both directions combined) | inside a node                |
| PCIe 4/5                      | ~32–64 GB/s                         | inside a node without NVLink |
| InfiniBand NDR, 1 NIC per GPU | ~50 GB/s                             | between nodes                |

Ranks are numbered node by node: node 0 gets ranks 0–7, node 1 gets 8–15, and so on. Because the
**last mesh axis changes fastest**, the last axis's groups are made of consecutive ranks, and
consecutive ranks share a node. So:

> **The innermost (last) axis stays on NVLink. The outermost (first) axis crosses machines.**

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/04_hardware.svg">
  <img alt="Good order keeps TP inside a node; bad order makes TP cross nodes" src="images/mesh/04_hardware.svg" width="100%">
</picture>

Same 8 GPUs, same two parallelisms, only the axis order differs. In the bad layout, TP (which
communicates inside every single layer) has to cross the network cable, and the whole model waits on
it.

### How chatty is each axis?

Order axes from "talks constantly" (innermost) to "talks rarely" (outermost):

| Axis                | When it communicates                                                 | How much it can hide                 | Usual place                      |
| ------------------- | -------------------------------------------------------------------- | ------------------------------------ | -------------------------------- |
| **TP** (+SP)  | inside every layer, forward and backward                             | little: the next op needs the result | innermost, NVLink                |
| **CP**        | inside every attention layer (K/V ring)                              | partly, behind attention math        | inside a node if possible        |
| **EP**        | twice per MoE layer (all-to-all out and back)                        | little                               | inside a node, or a fast network |
| **DP / FSDP** | once per step (DP) or once per layer (FSDP), always on weights/grads | a lot: overlapped with backward      | can cross nodes                  |
| **PP**        | once per micro-batch, only to the next stage                         | a lot, and very little data          | outermost, crosses nodes         |

### Which axis crosses the node boundary?

Multiply axis sizes **from the right** until you pass the GPUs per node. The axis where you pass it
is the first one that leaves the machine; everything to its right stays inside.

Example, 8 GPUs per node, `[dp, pp, cp, tp] = [4, 2, 1, 4]` on 32 GPUs: `tp=4` (4) → `cp=1` (4) →
`pp=2` (8, still one node) → `dp=4` (32, leaves). So TP and PP stay inside a node and only DP crosses
machines. With `tp=8` instead, PP would be the axis that crosses.

---

## 8. Meet the axes

Each parallelism splits a different thing. This picture shows, for 4 GPUs, what each GPU holds
(weights, left) and what part of the batch it processes (data, right):

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/05_what_each_gpu_holds.svg">
  <img alt="What each GPU holds under DP, FSDP, TP, PP, CP and EP" src="images/mesh/05_what_each_gpu_holds.svg" width="100%">
</picture>

| Axis                           | Splits                                  | Each GPU holds                 | Talks with                        | Collective                                          | Typical mesh name            |
| ------------------------------ | --------------------------------------- | ------------------------------ | --------------------------------- | --------------------------------------------------- | ---------------------------- |
| **DP** data parallel     | the batch                               | full model                     | other model copies                | all-reduce grads                                    | `dp`, `ddp`, `batch`   |
| **FSDP** / ZeRO-3        | batch + weights + grads + optimizer     | 1/N of everything              | everyone on the axis              | all-gather weights, reduce-scatter grads            | `dp_shard`, `fsdp`       |
| **HSDP**                 | FSDP inside a group, DP across groups   | 1/shard of everything          | two axes                          | both of the above                                   | `dp_replicate × dp_shard` |
| **TP** tensor parallel   | each layer's width (heads, MLP columns) | a slice of every layer         | the other slices                  | all-reduce (or all-gather + reduce-scatter with SP) | `tp`, `model`            |
| **SP** sequence parallel | the sequence, in norm/dropout regions   | (reuses the TP group)          | TP group                          | all-gather / reduce-scatter                         | shares `tp`                |
| **CP** context parallel  | each sequence into chunks               | full layers, a chunk of tokens | other chunks of the same sequence | ring send/recv of K/V (or all-gather)               | `cp`                       |
| **PP** pipeline parallel | the layers into stages                  | a few whole layers             | previous and next stage           | send / recv                                         | `pp`                       |
| **EP** expert parallel   | the MoE experts                         | some experts, shared attention | ranks holding other experts       | all-to-all tokens                                   | `ep`                       |

A few points that the table can't fit:

- **DP** is the only one that needs no change to the model. It is limited by the batch: 1024 GPUs
  with plain DP means a global batch of at least 1024 sequences.
- **FSDP** looks like TP in the picture (each GPU holds a quarter of each layer), but the difference
  is in the *data* column. FSDP gathers the full layer before computing and each GPU works on its own
  sequences. TP never gathers the weights; all TP ranks work on the *same* sequences and combine
  partial results.
- **TP** splits a matmul either by **columns** (each GPU computes some output features: attention
  heads, MLP up-projection) or by **rows** (each GPU holds some input features and produces a partial
  sum, which is all-reduced: attention output, MLP down-projection). A column split followed by a row
  split needs only one all-reduce per block.
- **CP** is "DP inside a sequence": outside attention, each token is independent, so CP ranks act
  like DP ranks. Only attention needs the other chunks' keys and values, which travel around a ring.
- **PP** cuts the model by depth. To keep all stages busy, the batch is cut into **micro-batches**
  that flow through the stages like cars on an assembly line. The idle time at the start and end is
  the **bubble**: about `(pp − 1) / micro_batches` of the step.
- **EP** only exists inside MoE layers. Each token is routed to its top-k experts; all-to-all ships
  tokens to the GPUs that own those experts and ships the results back.

---

## 9. Building a real mesh, one problem at a time

Meshes are easiest to understand by growing one. Suppose we fine-tune a 32-layer model.

**Step 1: one GPU.** No mesh. Training works, but it's slow.

**Step 2: 8 GPUs, the model fits.** Add DP: mesh `("dp",)` of size 8. Each GPU trains on its own
sequences, gradients are all-reduced once per step. Throughput ×~8.

**Step 3: the model no longer fits in one GPU.** Two choices:

- FSDP: same 1D mesh, but shard weights/grads/optimizer over it. Simple, great inside one node.
- TP: split each layer over 4 GPUs. Mesh `("dp", "tp") = (2, 4)`. TP goes **last**, so each TP group
  is 4 neighbouring GPUs on NVLink.

**Step 4: two nodes, 16 GPUs, and it still doesn't fit in 4 GPUs.** Add PP with 2 stages. Mesh
`("dp", "pp", "tp") = (2, 2, 4)`:

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/06_3d_mesh_16gpus.svg">
  <img alt="16 GPUs on 2 nodes as a dp=2, pp=2, tp=4 mesh" src="images/mesh/06_3d_mesh_16gpus.svg" width="100%">
</picture>

Read the picture with the rule from section 6:

- **TP groups** (orange rows): same dp, same pp → `{0,1,2,3}`, `{4,5,6,7}`, `{8,…,11}`, `{12,…,15}`.
  All inside a node. They talk every layer.
- **PP pairs** (green arrows): same dp, same tp → `{0,4}`, `{1,5}`, …, `{11,15}`. Stage 0 sends its
  activations down, stage 1 sends gradients back up. Still inside a node.
- **DP pairs** (blue): same pp, same tp → `{0,8}`, `{1,9}`, …, `{7,15}`. These are the only groups
  that cross the network, and they only talk once per step, while the backward pass is still running.

**Step 5: sequences get long** (32K tokens). Activations per GPU explode. Add CP: mesh
`("dp", "pp", "cp", "tp")`. CP sits next to TP because it talks inside every attention layer.

**Step 6: the model becomes a MoE.** Experts are carved out of the DP axis (section 10).

At every step, the mesh grows by one named axis and the code that builds the groups doesn't change.

---

## 10. Three tricks: multiplex, flatten, split

Not every parallelism gets a brand new axis. There are three common ways to fit one in.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/07_tricks.svg">
  <img alt="Multiplex SP on the TP axis, flatten dp x cp, split dp into dp/ep x ep" src="images/mesh/07_tricks.svg" width="100%">
</picture>

### 1. Multiplex: two parallelisms share one axis

**Sequence parallelism** (Megatron style) uses the **same GPUs as TP**. Inside attention and the
MLP, activations are split by heads/features (TP). In LayerNorm and dropout, which need every
feature of a token, they are split by sequence instead (SP). The model alternates, and the two never
run at the same moment, so they share the `tp` group. SP costs no extra GPUs and no extra axis; it
swaps TP's all-reduce for an all-gather + reduce-scatter pair (same bandwidth) and divides those
activations by `tp`.

### 2. Flatten: treat two axes as one

CP ranks hold **the same weights** and process different tokens, exactly like DP ranks. So
gradients are averaged over `dp × cp` together, as one group. PyTorch calls this flattening:
`mesh["dp", "cp"]._flatten("dp_cp")`. torchtitan also flattens `dp_shard × cp` so FSDP shards weights
over both.

### 3. Split: carve a new axis out of an old one

For MoE, the `dp` axis (size 4) is viewed as `(dp/ep = 2) × (ep = 2)`. Inside an EP group (pink)
each GPU owns different experts and tokens are exchanged with all-to-all. GPUs with the **same**
experts in different EP groups (blue) average those experts' gradients. No new GPUs are added: the
experts ride on GPUs that were already doing DP.

### Bonus: two meshes

Sometimes a parallelism doesn't factor neatly into the grid. torchtitan builds its expert axis out
of `dp_shard × cp (× tp)`, and Edward Yang's Mesh Zoo argues it's clearer to see that as **two
meshes** over the same GPUs: `pp, dp_replicate, dp_shard, cp, tp` outside the experts and
`pp, dp_shard_mod_ep, ep, tp` inside them. A mesh is only a recipe for process groups, so several
meshes over the same GPUs are perfectly legal.

---

## 11. One training step, axis by axis

Here is the order in which groups talk during one step of a `[dp, pp, cp, tp]` run with experts.
Read top to bottom.

| # | Moment                  | Axis / group                                           | What travels                                                                              |
| - | ----------------------- | ------------------------------------------------------ | ----------------------------------------------------------------------------------------- |
| 1 | Load batch              | —                                                     | each `(dp, cp)` pair reads its own rows / chunk; TP ranks read the same tokens          |
| 2 | Forward, each layer     | **tp**                                           | partial outputs of attention and MLP (all-reduce, or all-gather + reduce-scatter with SP) |
| 3 | Forward, attention      | **cp**                                           | K/V chunks around the ring                                                                |
| 4 | Forward, MoE layer      | **ep**                                           | tokens to their experts and back (2 × all-to-all)                                        |
| 5 | Forward, end of stage   | **pp**                                           | activations to the next stage (send / recv)                                               |
| 6 | Backward                | **pp**, **tp**, **cp**, **ep** | the same in reverse: gradients of activations                                             |
| 7 | Backward, while it runs | **dp × cp**                                     | weight gradients, bucketed and all-reduced (overlapped)                                   |
| 8 | Backward, experts       | **same-expert group × cp**                      | expert gradients                                                                          |
| 9 | Optimizer               | **dp × cp** (ZeRO-1)                            | each rank updates its share of parameters, then broadcasts them                           |

Notice the pattern: the inner axes (tp, cp, ep) show up **inside** layers; the outer ones (pp, dp)
show up **between** layers or once per step. That is section 7's rule, seen from the clock's side.

---

## 12. Writing it in code

### a) By hand with `torch.distributed.new_group`

This is what omni-train does (`omni_train/parallelism/process_groups.py`). The trick is to let a
tensor reshape do the bookkeeping:

```python
import torch
import torch.distributed as dist

dp, pp, cp, tp = 2, 2, 1, 2
grid = torch.arange(dist.get_world_size()).view(dp, pp, cp, tp)   # the mesh

def build(rows):                    # one group per row; return the one I'm in
    mine = None
    for row in rows.tolist():
        g = dist.new_group(row)     # EVERY rank must create EVERY group, in the same order
        if dist.get_rank() in row:
            mine = g
    return mine

# move the axis you want to the end, flatten the rest: each row is one group
tp_group = build(grid.movedim(3, -1).reshape(-1, tp))
pp_group = build(grid.movedim(1, -1).reshape(-1, pp))
dp_group = build(grid.movedim(0, -1).reshape(-1, dp))
dp_cp_group = build(grid.permute(1, 3, 0, 2).reshape(-1, dp * cp))   # flatten dp and cp
```

`movedim(axis, -1).reshape(-1, size)` is section 6's rule in one line: put the chosen axis last, then
every row holds ranks that differ only along it.

### b) With PyTorch's `DeviceMesh`

PyTorch (2.2+) has the same idea built in, and its FSDP2 / TP / DTensor APIs take a mesh directly:

```python
from torch.distributed.device_mesh import init_device_mesh

mesh = init_device_mesh("cuda", (2, 2, 2), mesh_dim_names=("dp", "cp", "tp"))

mesh["tp"]                         # 1D sub-mesh: my TP group
mesh.get_group("tp")               # the ProcessGroup behind it
mesh.get_local_rank("tp")          # my coordinate on that axis
dp_cp = mesh["dp", "cp"]._flatten("dp_cp")   # flatten two axes into one (private API in 2.6)

# e.g. fully_shard(model, mesh=mesh["dp"]); parallelize_module(model, mesh["tp"], plan)
```

On 8 processes this gives rank 3 the coordinates `{dp: 0, cp: 1, tp: 1}`, TP group `[2, 3]` and
`dp_cp` group `[1, 3, 5, 7]` (checked with `torchrun --nproc_per_node=8` on CPU, swapping `"cuda"`
for `"cpu"`).

### c) In JAX

Same concept, different spelling. The mesh names axes, and arrays say which tensor dimension is
split along which mesh axis:

```python
import jax
from jax.sharding import NamedSharding, PartitionSpec as P

mesh = jax.make_mesh((2, 4), ("dp", "tp"))
x = jax.device_put(x, NamedSharding(mesh, P("dp", None)))   # rows split over dp, cols replicated
w = jax.device_put(w, NamedSharding(mesh, P(None, "tp")))   # columns split over tp
```

### d) Print the groups of any mesh (no GPU needed)

Handy for checking a layout before renting machines:

```python
from itertools import product
from math import prod

def mesh_groups(shape: dict[str, int]) -> dict[str, list[list[int]]]:
    """For every axis, the groups of ranks that differ only in that axis."""
    names, sizes = list(shape), list(shape.values())
    strides = [prod(sizes[i + 1:]) for i in range(len(sizes))]   # last axis changes fastest
    rank = lambda coord: sum(c * s for c, s in zip(coord, strides))
    groups = {}
    for a, name in enumerate(names):
        others = [range(n) if i != a else [0] for i, n in enumerate(sizes)]
        groups[name] = []
        for base in product(*others):
            coord = list(base)
            members = []
            for k in range(sizes[a]):
                coord[a] = k
                members.append(rank(coord))
            groups[name].append(members)
    return groups

for axis, gs in mesh_groups({"dp": 2, "pp": 2, "cp": 1, "tp": 2}).items():
    print(f"{axis:>3}: {gs}")
#  dp: [[0, 4], [1, 5], [2, 6], [3, 7]]
#  pp: [[0, 2], [1, 3], [4, 6], [5, 7]]
#  cp: [[0], [1], [2], [3], [4], [5], [6], [7]]
#  tp: [[0, 1], [2, 3], [4, 5], [6, 7]]
```

---

## 13. The mesh in omni-train

`strategy: 5d` builds one grid, **`[dp, pp, cp, tp]`, TP fastest**, in
`omni_train/parallelism/process_groups.py` (`ParallelContext`). The YAML block is the mesh shape:

```yaml
strategy: 5d
num_gpus: 8
parallelism:
  dp: auto      # = num_gpus / (tp * cp * pp) = 2
  tp: 2
  sp: true      # multiplexed on the tp group (section 10.1)
  cp: 1
  pp: 2
  ep: 1         # carved out of dp (section 10.3)
  zero1: true   # shards AdamW state over the dp × cp group
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/08_omnitrain_5d_8gpu.svg">
  <img alt="omni-train's 8-GPU layout dp=2, pp=2, cp=1, tp=2" src="images/mesh/08_omnitrain_5d_8gpu.svg" width="100%">
</picture>

### Every group `ParallelContext` builds, and what uses it

| Group                                                | Built as                                       | Used for                                                                                 | Code                                         |
| ---------------------------------------------------- | ---------------------------------------------- | ---------------------------------------------------------------------------------------- | -------------------------------------------- |
| `tp_group`                                         | vary `tp`                                    | TP all-reduce / SP all-gather + reduce-scatter; with SP, summing grads of non-TP weights | `tensor_parallel.py`, `data_parallel.py` |
| `cp_group` (+ `cp_next_rank` / `cp_prev_rank`) | vary `cp`                                    | ring attention: pass K/V to the neighbour                                                | `context_parallel.py`                      |
| `pp_group` (+ `pp_next_rank` / `pp_prev_rank`) | vary `pp`                                    | send activations forward, gradients back                                                 | `pipeline_parallel.py`                     |
| `dp_group`                                         | vary `dp`                                    | built for completeness; the gradient and ZeRO code use the flattened `dp_cp_group`     | —                                           |
| `dp_cp_group`                                      | vary `dp` **and** `cp` (flattened)   | averaging dense gradients; ZeRO-1 parameter ownership and broadcast                      | `data_parallel.py`, `zero.py`            |
| `ep_group`                                         | split `dp` into `[dp/ep, ep]`, vary `ep` | MoE all-to-all                                                                           | `expert_parallel.py`                       |
| `expert_dp_cp_group`                               | vary `dp/ep` **and** `cp`            | expert gradients (sum, divided by `dp × cp`)                                          | `data_parallel.py`                         |
| `embed_tie_group`                                  | first + last pp stage                          | tied embedding / LM head gradients                                                       | `data_parallel.py`                         |

### Worked examples (printed from the real grouping code)

`[dp, pp, cp, tp] = [2, 2, 1, 2]`, `ep = 1` (the picture above):

```
tp_group     {0,1} {2,3} {4,5} {6,7}
pp_group     {0,2} {1,3} {4,6} {5,7}
dp_group     {0,4} {1,5} {2,6} {3,7}
dp_cp_group  {0,4} {1,5} {2,6} {3,7}      same as dp_group because cp = 1
embed_tie    {0,2} {1,3} {4,6} {5,7}      first + last stage
```

`[dp, pp, cp, tp] = [2, 1, 2, 2]`, `ep = 2` (MoE, long sequences):

```
tp_group            {0,1} {2,3} {4,5} {6,7}
cp_group            {0,2} {1,3} {4,6} {5,7}
dp_group            {0,4} {1,5} {2,6} {3,7}
dp_cp_group         {0,2,4,6} {1,3,5,7}    dp and cp flattened
ep_group            {0,4} {1,5} {2,6} {3,7}    dp = 2 split into 1 × 2: the EP group is the whole dp axis
expert_dp_cp_group  {0,2} {1,3} {4,6} {5,7}    same experts, different cp chunk
```

Each rank can print its own place with `print(pc)` (`ParallelContext.__repr__`), e.g.
`rank 5: dp=1/2 pp=0/2 cp=0/1 tp=1/2 ep=0/1 sp=True`.

### How it compares to other frameworks

| Framework     | Axis order (outer → inner)                                     | Notes                                                                               |
| ------------- | --------------------------------------------------------------- | ----------------------------------------------------------------------------------- |
| omni-train 5d | `dp, pp, cp, tp`                                              | EP carved out of dp; SP on tp; dense grads over flattened dp×cp                    |
| torchtitan    | `pp, dp_replicate, dp_shard, cp, tp`                          | FSDP over flattened `dp_shard × cp`; EP carved out of `dp_shard × cp (× tp)` |
| Megatron-Core | default order string `tp-cp-ep-dp-pp` (listed inner → outer) | PP outermost                                                                        |

All of them agree on the important part: **TP innermost**. Where they differ (is PP or DP outermost?)
both choices are reasonable, since both axes talk rarely and can hide their communication. With
omni-train's order, whether PP or DP crosses machines depends on the sizes (section 7's
"multiply from the right" rule).

What omni-train's mesh doesn't do yet (see [5D_PARALLELISM.md](5D_PARALLELISM.md)): FSDP/HSDP on
the dp axis inside 5d (only ZeRO-1), Ulysses-style sequence parallelism, and a separate expert mesh.

---

## 14. Mistakes that hang or silently break training

| Mistake                                                                    | Symptom                                                                                         | Fix                                                                                                                                                                       |
| -------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------- | ------------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| Axis sizes don't multiply to the world size                                | error at startup (or a wrong grid)                                                              | `dp × pp × cp × tp = num_gpus`; omni-train checks it, `dp: auto` fills it in                                                                                       |
| Ranks create groups in different orders, or only the groups they belong to | **hang** at the first collective                                                          | every rank calls `new_group` for every group, in the same order (the `build` loop above)                                                                              |
| TP across nodes                                                            | very slow steps, low GPU use                                                                    | put TP last and keep `tp ≤ GPUs per node`                                                                                                                              |
| Forgetting CP when averaging gradients                                     | each CP rank only saw its own chunk, so CP ranks step differently and their weights drift apart | average over the flattened `dp × cp` group                                                                                                                             |
| Expert gradients divided by the wrong group size                           | loss still goes down, but experts learn at the wrong rate                                       | omni-train divides by `dp × cp`, not by the expert group's size; its `-m dist` tests compare **every gradient**, because AdamW hides a constant gradient scale |
| Tied embeddings split by PP without syncing                                | the two copies drift apart                                                                      | sum their gradients over the first + last stage (`embed_tie_group`)                                                                                                     |
| Ranks deciding the layout independently (e.g. measuring free memory)       | different meshes on different ranks → hang                                                     | decide on rank 0 and share it (omni-train's `strategy: auto` does this through the rendezvous store)                                                                    |

---

## 15. Cheat sheet

```
mesh       = arange(world_size).reshape(sizes), with a name per axis
coordinate = where my rank sits on each axis (last axis changes fastest)
group(a)   = ranks equal on every axis except a
#groups(a) = world_size / size(a); each rank is in exactly one per axis
order      = chattiest axis last (on NVLink), quietest first (across nodes)
             TP > CP > EP > DP/FSDP > PP
tricks     = multiplex (SP on tp), flatten (dp×cp), split (dp → dp/ep × ep), or a second mesh
```

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/mesh/dark/09_decision_flow.svg">
  <img alt="Decision flow: which mesh axes to add, one question at a time" src="images/mesh/09_decision_flow.svg" width="100%">
</picture>

In omni-train you rarely need to walk this tree yourself: `strategy: auto` (and
`python -m omni_train.advisor --config config.yaml`) measures the model, data and GPUs and picks the
layout, and `python -m omni_train.planner` shows the memory of every option.

---

## 16. Further reading

- Edward Z. Yang, [The Parallelism Mesh Zoo](https://blog.ezyang.com/2025/08/the-parallelism-mesh-zoo/):
  how each parallelism maps onto mesh axes (notes in [PARALLELISM_MESH_ZOO.md](PARALLELISM_MESH_ZOO.md)).
- PyTorch, [Getting Started with DeviceMesh](https://pytorch.org/tutorials/recipes/distributed_device_mesh.html).
- Hugging Face, [The Ultra-Scale Playbook](https://huggingface.co/spaces/nanotron/ultrascale-playbook):
  every parallelism, with memory and bandwidth math.
- JAX, [Distributed arrays and automatic parallelization](https://docs.jax.dev/en/latest/notebooks/Distributed_arrays_and_automatic_parallelization.html)
  and [Manual parallelism with shard_map](https://docs.jax.dev/en/latest/notebooks/shard_map.html).
- NVIDIA, [Megatron-Core `parallel_state`](https://docs.nvidia.com/megatron-core/developer-guide/0.15.0/apidocs/core/core.parallel_state.html).
- In this repo: [5D_PARALLELISM.md](5D_PARALLELISM.md), [LONG_SEQUENCE_TRAINING.md](LONG_SEQUENCE_TRAINING.md),
  `omni_train/parallelism/process_groups.py`.

---

*The figures are SVGs drawn by `docs/images/mesh/make_figures.py` (plain Python, no dependencies), in a light
set and a dark set (`images/mesh/dark/`); GitHub shows the one matching your theme. Edit and re-run it to
change them: `python docs/images/mesh/make_figures.py`.*
