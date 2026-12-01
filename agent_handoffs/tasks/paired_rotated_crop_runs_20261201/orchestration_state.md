# Running: approved cropped paired scenarios

Actual wind scenario started 2026-12-01 05:43:49 UTC on GPU 1, UUID GPU-b02858c1-29c3-9ea9-33b1-831c33f8cf75. Controller PID 1808957/start 96312010, worker PID 1808960/start 96312035; tool session 51532. Wall/CPU soft cap 144,000 s (40 h), CPU hard cap 144,010 s; memory/file/log/cleanup guards unchanged. Controller launch deadline is 2026-12-02 21:43:49 UTC. No guard is completion.

Native setup passes on 259 rows × 202 columns / 46,646 active cells. Cold initial host/device holders match (digest e95e4c2acdb5885ca6a0f04cf39b223eff51747dc5e1ca3fd0b4962ff83de552); the initial diagnostic archive is complete and stderr is empty as of the live receipt. Progress only updates the wind clock at complete 300-second blocks; a stale setup-stage progress record during the first block does not imply failed setup.

Live serial coordinator PID 1811540/start 96323727, session 88363, is waiting for A. It will run B with its own 40-hour guard only after A physically completes, then compare actual native water exports and render common-scale whole-sequence movies. No automatic retry on incomplete runs. Native results/movie histories/comparison are pending; no whole-scenario completion claimed.

Live timing monitor PID 1811548/start 96324082, session 39045, checks completed-frame metadata every five seconds. No within-block progress is inferred. Final monitor status uses one exit observation plus a finally update. Actual source/helper/control files are hash-bound/read-only. Do not modify them or the run ref while these processes are active.

Selected immutable runtime lock SHA: 413a15ee102717265887810bc55161c645bb1bf93029103161499f166a5ba0d8. Native MAPLE C4, SYRUP D1, unused LEAF C4a, MASY 846c301 on fixed refs/heads/run/paired-rotated-crop-20261201. Publishing task helper/doc records on the working branch does not update this run ref. Sources must not be rebound mid-run or at the queued B launch.

Shared new native genesis manifest SHA d20d0a3dad295fb11d289f641379b915a467339d9fe96572523753311bc7bf8e. Both inputs reference it; initial source references and all 30 regional fields agree. Wind margins are native 16 m on both axes, original global SE/SW mapped to local 113.08087/203.08087 degrees. No plants. Temporary dry-assumed wind and fixed downhill water-outlet approximation remain explicit.

All old stopped runs/data and protected unrelated files are preserved. Actual arrays/forcing/terrain/raw payload logs remain local. Source-only Claude review cycles are complete, final high/medium count zero. Generic combined physical restart and scientific validation remain unqualified. Use running_receipt.json, pair_pipeline_LOCAL_ONLY.json and wind_block_timings_LOCAL_ONLY.json for actual identities/status.
