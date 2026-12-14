# koboldcpp (fork)

A fork of [LostRuins/koboldcpp](https://github.com/LostRuins/koboldcpp), an LLM inference
server built on [llama.cpp](https://github.com/ggml-org/llama.cpp). It adds prompt-cache
checkpointing for long conversations. For general use, get the
[upstream releases](https://github.com/LostRuins/koboldcpp/releases/latest). Upstream's
documentation is in the [main README](../README.md).

## Why

Some hybrid models keep recurrent state that cannot be rewound to an arbitrary token. When a
client edits or trims an earlier part of a conversation, the server can only resume from a
saved state, so where those states are placed decides how much of the prompt is processed
again.

## What this fork changes

**Checkpoint timing and eviction**, mostly in
[`gpttype_adapter.cpp`](../gpttype_adapter.cpp):

- Saves model state at several depths while a long prompt is being read, and again at the
  prompt boundary, instead of only at the end.
- Limits checkpoints by a memory budget, and chooses what to write and evict with one rule
  based on the cost of reprocessing the gaps between them.
- Marks checkpoints that no longer match the conversation and reclaims them first.
- Aligns context trimming to the cache, so a full context window does not slide on every turn.

In one live test, a 61,000-token conversation whose last reply had been trimmed reprocessed
351 tokens instead of 15,658. That is one edit pattern on one setup; other edits reprocess
more.

Turn it on with `--smartcachegrid [MB]`. It is off by default.

**Speculative decoding with a grammar:** draft tokens can be used while a grammar constrains
the output.

**Fork CI:** a build on pushes to `main` that installs the result on a self-hosted server.

## What is upstream's

Everything else: the server, the API, the KoboldAI Lite UI, the model backends and the
original SmartCache feature that this work extends.

See [the fork's pull requests](https://github.com/Addrick/koboldcpp/pulls?q=is%3Apr) for the
changes, or the commits marked `DP-` on `main`. Licensed under the
[same terms as upstream](../LICENSE.md).
