# Movies from the complete tripled-rain wind scenario

The diagnostic renderer reads the single completed wind-water-wind-water
history directly. It authenticates the independently verified native result,
effective guard, original launch and genuine original-parent wait receipts,
then the history manifest, static reference, index and every frame. It neither
joins recovery epochs nor imports or runs a native model.

Six movies are produced: individual total elevation, delta elevation and
surface water depth; a three-panel movie; a 15-second three-panel movie showing
all saved states; and a 15-second movie with constant model-time progression
across wind, rainfall and recession. Ordinary movies retain every saved state
at six frames per second. The all-state 15-second version changes playback
rate while retaining every state.

The constant-time version uses 450 frames at 30 fps and exact rational model
clocks, including the original first and final endpoints. Each video frame
shows the latest saved state at or before its target model clock. Saved fields
are held; they are never interpolated. Some source states repeat and some are
omitted. Captions distinguish the current model event from the held state's
event, phase and clock; the final video frame has a declared 1/30-second hold.
The receipt records the full mapping and the repeat/omit counts.

The irregular mask and native lower origin are preserved. Elevation is in
metres; delta and water depth are displayed in millimetres. Delta is relative
to the actual initial native surface. Each field uses one scale across the
whole history. Water uses a symmetric-log scale with a linear region below
0.01 mm. Initial, peak-water and final PNG previews are also retained.

Rendering uses CPU only, an empty CUDA visibility setting, single-thread
numerical libraries and ffmpeg, lowered niceness and a bounded owned-child
launcher. Both active GPU simulations and all model/source locks are untouched.

The original implementation is in
`agent_handoffs/tasks/tripled_wind_movies_20261209/render_history_02.py`.
After its CPU execution session ended during the sixth encoding, the five
finished movies and three PNGs passed independent hash, media metadata and
full-decoding checks. The bounded recovery renderer `render_history_03.py`
encoded only the missing constant-time movie. It protected every completed
output and the original interrupted partial before and after rendering, then
published the new movie and combined six-entry receipt without overwriting
an existing file.

Thirteen synthetic checks passed independently, and Claude accepted the
recovery source. Its owned CPU child exited 0 and was reaped. All six completed
movies decode without errors; the constant-time movie has exactly 450 frames
at 30 fps and a 15-second duration. Original outputs and the native history
remain unchanged. Initial, peak-water and final preview hashes were verified;
the peak and final previews were visually inspected.

Original sources, plans and review attempts remain retained. Model arrays,
forcing, checkpoints, movies and actual rendering plans stay local. Read
the output directory's `INDEX.md` and the task's local render/media receipts
for the artifacts and exact timing/provenance.
