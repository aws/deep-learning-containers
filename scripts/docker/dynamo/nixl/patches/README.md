# NIXL LIBFABRIC plugin patches

Upstream NIXL fixes missing from the NIXL version a backend ships, applied when `build_libfabric_plugin.sh` builds the
LIBFABRIC plugin for EFA images: one directory per NIXL version (`<nixl-version>/`), each patch named
`<n>-<topic>-nixl-<PR>.patch` after its upstream pull request (the build links it in the image's OSS modification notice).
Drop a directory once no backend ships that NIXL version.

## 1.5.0

For the NIXL bundled in TensorRT-LLM 1.4.0rc2.post1, which can't be replaced with a newer wheel. Each diff is the upstream
commit's, unchanged.

| Patch              | Upstream            | Fixed in | Why                                                                                                                                             |
| ------------------ | ------------------- | -------- | ----------------------------------------------------------------------------------------------------------------------------------------------- |
| `0001-…-nixl-2308` | ai-dynamo/nixl#2308 | 1.5.2    | The progress thread and the caller use an EFA endpoint without a common lock, which can corrupt provider state and abort or hang KV transfer    |
| `0002-…-nixl-2470` | ai-dynamo/nixl#2470 | 1.5.1    | CUDA reports no context for VMM allocations (TensorRT-LLM's KV cache manager V2), so every KV transfer failed with "Failed to set CUDA context" |

Not carried: ai-dynamo/nixl#2529 (1.5.2) makes the plugin disable EFA's unsolicited write receive even when built against
old libfabric headers. This build uses the EFA installer's headers, which declare the option, and fails if they don't.
