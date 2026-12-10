# Completed tripled-rain pair: null-case movies

All six null-water-null-water movies are complete and verified. The CPU renderer exited 0 and was genuinely reaped after 453 seconds. All six files passed full CPU decoding, exact frame-count/rate/duration and hash checks; all three previews passed hash and visual checks. The native scenario was independently verified complete by Root before rendering.

All videos cover the entire saved history, including both periods of zero wind, both storms and their actual native recession. Those wind periods retain native avalanche/creep outcomes. The footprint is the full rotated crop: an irregular 259 × 202 grid with 46,646 active cells at 25 cm. The three panels show total elevation in metres, change from the original initial surface in millimetres, and surface-water depth in millimetres. Water uses a symmetric-log scale, linear below 0.01 mm. No physical field is interpolated.

| Null-water-null-water movie | Playback |
|---|---|
| [Total elevation](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/null_water_null_water_total_elevation.mp4) | All 220 saved states, 6 fps, 36⅔ seconds |
| [Delta elevation](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/null_water_null_water_delta_elevation.mp4) | All 220 saved states, 6 fps, 36⅔ seconds |
| [Water depth](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/null_water_null_water_water_depth.mp4) | All 220 saved states, 6 fps, 36⅔ seconds |
| [Three panels](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/null_water_null_water_triptych.mp4) | All 220 saved states, 6 fps, 36⅔ seconds |
| [15 seconds: all saved states](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/null_water_null_water_triptych_15s_all_saved_states.mp4) | All 220 states shown once; equal playback per saved state, variable model-time rate |
| [15 seconds: constant model-time rate](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/null_water_null_water_triptych_15s_constant_model_time.mp4) | 450 frames at 30 fps; exact uniform model-clock targets, causally holding the latest saved state |

The constant-time version can repeat or omit saved states. Its first frame is the original initial state; its last frame is the actual final state, held for the final 1/30 second. Its receipt contains the exact Fraction target-clock/source-frame mapping. The all-saved version preserves every stored state but speeds model time up and down as snapshot spacing changes. These are distinct playback choices.

Colour scales remain fixed throughout each movie. Each scenario's scales were selected from its own history, so equal colours in the wind and null films need not represent equal elevation changes or water depths. Read the colour bars when comparing them.

For comparison, the original [wind-water-wind-water 15-second constant-time film](../../tripled_rain_pair_20261207/wind_1080/movies_01_LOCAL_ONLY/wind_water_wind_water_triptych_15s_constant_model_time.mp4) remains unchanged. Root's [sediment-export comparison CSV](../comparison_LOCAL_ONLY.csv) and [comparison notes](../comparison_LOCAL_ONLY.md) use direct authenticated native outlet accounting, not an estimate from these images.

Both scenarios use the same original source/runtime lock `47fc50b75dee91e479dee6cbaf6f0051876ca05fb817c409a8608b6a4f16d2c1` and identical initial holders. This pair excludes the newer 5 cm wind-erosion-water-loss experiment and its source changes. Rendering uses CPU only; it performs no model transport, modifies no native state and makes no scientific-validation claim.

Preview images: [initial](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/initial.png), [peak water](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/peak_water.png), [final](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/final.png). The Root completion proof, local metadata preflight, exact plan, source-only review, genuine CPU-render wait and media verification are separate retained receipts; source review is not a physical or media pass by itself.

Receipts: [CPU-render wait](render_exit_LOCAL_ONLY.json), [complete render receipt](../../tripled_rain_pair_20261207/null_1080/movies_01_LOCAL_ONLY/render_receipt.json), [full media verification](media_verification_LOCAL_ONLY.json), [source-only review disposition](claude_report.md).
