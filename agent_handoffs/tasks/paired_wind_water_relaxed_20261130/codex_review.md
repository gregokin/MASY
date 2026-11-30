# Independent acceptance and review dispositions

Claude authored the CPU helper; Root inspected the actual native APIs and tested real native fixtures. Independent Claude reviews are archived under `relax_review`, `relax_review02`, `gpu_review` and `final_review`; exact sessions and hashes are in `preprocessing_acceptance.json`. There were no high findings. All confirmed medium findings are closed:

1. Bitwise DEM input check: the actual full case passes, without resampling or relaxing native validation.
2. Persistence and JSON: the exact worker block and full-record JSON serialization passed on a real native fixture. Actual GPU fixture and full CUDA read-back checks also pass.
3. Controller ownership: signal flags and full spawn/metadata/finally ownership replace the original SIGTERM gap. An actual owned-child termination/reaping test passes. The original CPU attempt was stopped and reaped under Root supervision; its source is retained.
4. Export orientation: an asymmetric native fixture passes. Explicit flipped target read-back, NoData and original-file hash checks were added and passed on the full GeoTIFF.
5. GPU failure evidence: the worker now catches failures, preserves a typed native scalar/class packet and rethrows. The original full solve converged; its distinct post-save failure logs are retained. A new full nonconvergence run was not created solely to test logging.
6. Export source: host-only publication intentionally uses the CPU descriptor for the exact same commit and package digest. It executes no GPU physical state on CPU.
7. Cached sums: Root reproduced 49 CPU/CUDA sum differences, at most 1.1368683772161603e-13 kg. No baseline or tolerance changed. The unchanged CUDA predicate passes on two independent loads, with zero-iteration stability and exact complete-state hashes. The initialization contract is explicitly CUDA-only.
8. Manifest claims: actual counter, clock, reference, base and mask checks replace literals; CPU status is measured. Audit 02 passes. Runtime versions are recorded, the new manifest is exclusive and versioned, and the old manifest and all data remain unchanged.

Low findings and limits: RSS is labelled as polled, and negative exit reasons are explicit. Closed edges, 34°/1e-6/10000 controls and absence of an airborne seed are checked. No-wrap evidence rests on the native closed-topology implementation, not a zero-iteration diagnostic. Source preservation is labelled as asserted in the original solve. Exact attempt sources were archived before I/O corrections. Required artifact hashes, the elevation/reference relationship, input hashes and source identity are checked before publication. Case context and the frozen regional plane are bound for later reuse.

Only standalone avalanche preparation, its GeoTIFF and its complete CUDA initial bed are accepted. No coupled run has launched. Full-footprint water outlets require the documented native follow-up under the user's approved continuation and closure policy. Terrain, forcing datasets, saved arrays and raw model logs remain local.
