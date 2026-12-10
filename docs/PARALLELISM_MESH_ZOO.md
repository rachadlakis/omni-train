# The Parallelism Mesh Zoo: notes

Source: Edward Z. Yang, ["The Parallelism Mesh Zoo"](https://blog.ezyang.com/2025/08/the-parallelism-mesh-zoo/), 30 August 2025.
These are summary notes in my own words, not a copy of the post. Read the original for the full argument.
The last section compares the post's meshes with omni-train's `strategy: 5d`.

---

## The idea

A **device mesh** (PyTorch `DeviceMesh`, JAX `Mesh`) arranges the GPUs of a cluster into an N-D tensor with named axes, e.g. shape `(128, 8)` with names `["dp", "tp"]`.
- You shard a tensor along one mesh axis. When the shards depend on each other, you run collectives along that same axis.
- The mesh tells you **who holds the other shards**, which means who you have to talk to.
- The axes mirror the physical network. GPUs inside a node talk over fast NVLink, and nodes talk to each other over slower InfiniBand. So the innermost axis is the node, and the outer axes group nodes together.
- Think of the mesh as a self-similar (fractal) structure, not a grid. Communication over an outer axis means "every GPU 0 on every node talks to each other, every GPU 1, …".

A new parallelism can be:
- **orthogonal:** it gets a new mesh axis,
- **multiplexed:** it reuses an existing axis (it never runs at the same time as that axis's owner), or
- **a separate hierarchy:** a second mesh that doesn't factor into the first one (EP, see below).

## tl;dr: strategy → mesh

| Strategy | Typical mesh |
|---|---|
| DP, FSDP | `["dp"]` |
| HSDP | `["dp_replicate", "dp_shard"]` |
| DP+TP, DP+TP+SP | `["dp", "tp"]` |
| DP + Ulysses SP | `["dp", "sp"]` (verl) |
| DP+CP | `["dp", "cp"]` |
| DP+CP+TP | `["dp", "cp", "tp"]` |
| PP+DP+… | `["pp", "dp", …]` (torchtitan), `["dp", "pp", …]` (Megatron) |
| PP+DP+CP+TP+EP | `["pp", "dp_replicate", "dp_shard_mod_ep", "dp_shard_in_ep", "cp", "tp"]` (torchtitan) |

## The zoo

### Data parallel (DP)
- Shard the input on the batch axis and all-reduce the gradients. On its own it needs no mesh structure.
- As a 1-D mesh it's called `["dp"]`, `["ddp"]` or, in JAX, `["batch"]`. JAX uses that name because you annotate tensor dims with mesh axes, e.g. `P("batch", None)`.

### Fully sharded data parallel (FSDP)
- DP where the weights are also sharded over all GPUs. All-gather before each use, reduce-scatter the gradients in backward.
- The collectives span every device, so there's no new axis. The mesh is still `["dp"]`, sometimes named `["fsdp"]`.

### Hybrid sharded data parallel (HSDP)
- Shard (FSDP) only up to the size where all-gather/reduce-scatter still perform well, then replicate those shards (DP) over the rest of the cluster.
- This is the classic first 2-D mesh: `["dp", "fsdp"]` or `["dp_replicate", "dp_shard"]`. The batch is split over both axes.
- Gradients reduce hierarchically: reduce-scatter over `dp_shard`, then all-reduce over `dp_replicate`.
- It also suits fault tolerance, where losing one replica's samples is acceptable.

### Tensor parallel (TP)
- Shards the feature dimension of the matmuls. A linear layer is either **column-wise** or **row-wise**, and column-wise attention projections amount to splitting over heads.
- Why use it:
  1. DP can only grow up to the batch size, and a very large batch hurts the model.
  2. It's the first step toward smaller activations.
- Its communication is exposed (unless you use async TP), so TP stays **inside a node** and is the innermost axis: `["dp", "tp"]`. JAX calls it `["batch", "model"]`. The post warns that "2D parallelism" is an ambiguous name for this.
- Intra-node TP doesn't reduce the inter-node FSDP traffic. Pushing TP across nodes is slow, so if FSDP collectives are still too big, add HSDP: `["dp_replicate", "dp_shard", "tp"]`.
- Footnotes:
  - Sharding spreads to intermediate activations. Between a column-wise and a row-wise linear, the activation is sharded on the TP axis.
  - TP lowers peak memory even without SP, because it never all-gathers a full weight matrix. Its peak comes from all-gathering activations.

### Sequence parallel (SP, Megatron / Ultra-Scale Playbook style)
- With plain TP, LayerNorm and the other ops outside the matmuls still need the full hidden dimension, so they keep full activations.
- SP shards those regions on the **sequence** dimension instead. The model alternates between TP regions (hidden dim sharded) and SP regions (sequence dim sharded).
- They never run at the same time, so SP is **multiplexed onto the `tp` axis**, and the mesh stays `["dp", "tp"]`.
- Selective activation checkpointing that recomputes the unsharded activations makes the memory win much bigger. Plain checkpointing helps less because of the activation all-gather.

### Ulysses sequence parallel (DeepSpeed Ulysses, used in verl)
- Shard the input on the sequence dimension. Around attention, an all-to-all re-shards on **heads**, and a second all-to-all restores sequence sharding afterwards.
- It competes with TP for the head dimension. It's sometimes used *instead of* TP (e.g. in MoE models) because it needs less communication, at the cost of replicating the attention weights.
- verl, with its FSDP backend, uses `["dp", "sp"]`.

### Context parallel (CP)
- Also shards the sequence, but attention runs distributed over the whole context instead of re-sharding on heads. That's done either with a plain all-gather of K/V (Llama 4) or with **ring attention**, which overlaps communication with compute.
- It never touches heads, so it's **orthogonal to TP** (TP shards hidden, CP shards sequence): `["dp", "cp", "tp"]`. Megatron implements it with its own `HyperCommGrid`.
- Outside attention, CP behaves like data parallelism. So FSDP usually shards over a **flattened** `dp_shard × cp` axis (torchtitan's `dp_shard_cp`).
- `dp_cp` is also the group you all-reduce over for a global loss average.

### Pipeline parallel (PP)
- Disliked because the model has to be split into stages and DTensor and automatic sharding don't fit it well.
- It still sits in the mesh, because it decides how the GPUs are organised. torchtitan uses its axis only to build process groups for point-to-point sends.
- Axis order (`["pp", "dp", …]` vs `["dp", "pp", …]`) barely matters, since it's inter-node either way.
- It needs little bandwidth, and latency is hidden by sending asynchronously and moving on to the next microbatch.

### Expert parallel (EP)
- Applies only inside the MoE expert region. Whole experts live on a GPU, so it isn't FSDP-style parameter sharding.
- torchtitan with everything on splits `dp_shard` into `dp_shard_mod_ep` × `dp_shard_in_ep`:
  - `dp_shard_mod_ep` is usually 1. When it isn't, it adds FSDP sharding of the expert weights.
  - `dp_shard_in_ep × cp (× tp)` together form the EP axis.
- It's clearer as **two meshes**:
  - outside experts: `["pp", "dp_replicate", "dp_shard", "cp", "tp"]`
  - inside experts: `["pp", "dp_shard_mod_ep", "ep", "tp"]`
- With two meshes, TP could even have a different size inside and outside the experts (torchtitan PR #1660 explores this).

## Conclusion
- Meshes let you compose parallelisms fairly easily, e.g. TP fills the devices that DP can't use without an oversized batch.
- Stacking them isn't always clean, though: SP shares an axis, CP gets flattened with DP for FSDP, and EP effectively needs its own mesh.
- In the end a mesh just creates process groups. Swapping between several meshes is allowed ("have fun").

---

## How omni-train's `strategy: 5d` compares

`omni_train/parallelism/process_groups.py` puts every rank on a grid **`[dp, pp, cp, tp]`, with TP fastest-varying**. In the post's terms:

| Post | omni-train 5d |
|---|---|
| TP innermost, on NVLink | Same: `tp` is the last (fastest) axis |
| SP multiplexed on `tp` | Same: `sp: true` reuses the TP group, no extra axis |
| CP orthogonal to TP, `["dp","cp","tp"]` | Same: the grid has a dedicated `cp` axis (ring attention, no zig-zag yet) |
| Global loss / grad average over `dp_cp` | Same: dense grads are averaged over DP×CP (`data_parallel.py`) |
| PP placement (`["dp","pp",…]` Megatron order) | Megatron order: `[dp, pp, …]` |
| EP carved out of DP (`dp_shard_mod_ep × dp_shard_in_ep`) | Same idea: `dp_rank = chunk * ep + ep_rank`, expert groups shaped `[dp/ep, ep, pp, cp, tp]`. EP doesn't fold in CP/TP the way torchtitan's does |
| FSDP / HSDP on the DP axis | Not under 5d: there's only optional **ZeRO-1** (optimizer-state sharding) over DP. FSDP is a separate strategy and doesn't combine with TP/PP |
| Ulysses SP (`["dp","sp"]`) | Not implemented |
| Separate meshes inside/outside experts | Not implemented (one grid; TP size is the same everywhere) |

Gaps the post points at, roughly by value:
- **HSDP / FSDP over the DP(×CP) axis** inside 5d. ZeRO-1 shards only the optimizer state, not weights or gradients.
- **Ulysses** as an alternative to CP for long sequences on MoE / head-rich models.
- A **separate expert mesh**, so TP can differ inside the MoE region.
