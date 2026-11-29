# Moab/Jornada eight-day computational check — November 28–29, 2026 UTC

**The described eight-day hybrid case completed on GPU 0 and passed the independent final audit.** Both native wind events, the 5 mm reduced-rain day, the 24 mm full storm with physical recession, eight daily E/T and plant-feedback updates, and one weekly growth update completed. This establishes computational operation of this bounded case and frozen source combination. Scientific validation, multi-year performance and combined physical restart remain separate work.

## Case and source identity

The case retains MAPLE's exact Moab Stream 3 DEM/base crop: 128 × 128 cells at 0.25 m, 13,125 active cells, an irregular footprint, sloping physical terrain and the observed exterior ring. Native wind uses the frozen regional-plane/local FFT route, 16 m padding, `flat_reference_residual` / `open_support`, and the previously selected periodic wind boundaries. Jornada soil has three 10 cm layers. Native LEAF generated 10,146 plants for the 10% grass/10% shrub target, with the user-approved root remapping to the modeled 30 cm.

The user corrected the full storm to **240 seconds at 360 mm/hour: 24 mm**. The separate 5 mm reduced-rain day remains unchanged, giving 29 mm total scenario precipitation. No 240-minute storm was launched. The weather threshold remains 5 mm, with equality selecting the reduced attempt. The daily supplied PET, vegetation/soil parameters, two half-second wind events and weekly growth cadence retain their previous settings.

| Project | Actual frozen runtime commit |
| --- | --- |
| MAPLE | `c4b9343706240d3f98e9abb9c7274958a45438cc` |
| SYRUP | `241c14fb8cb04bb74bce7775c090aeb04844424f` |
| LEAF | `7b744951c42518e0f09bbf30304faa64a0ec5cd3` |
| MASY | `3062000d61af11b9e2f5038614bb15feeccb9f44` |

All four model-package digests equal the previously reviewed integration code. MASY's runtime commit above contains only the already published documentation changes relative to tested code `672fb2f`; the original run evidence retains its original identity. These are explicitly selected integration revisions, not a claim about arbitrary future upstream versions.

## Numerical correction and actual execution

The first 240-second attempt on GPU 3 reached accepted native storm completion after **960.55 simulated seconds of recession**, with native water and sediment closure. It then refused the first post-storm wet-day fragment: the first trial timestep was 3,600 seconds, with only 12 allowed halvings and a 50,000-step daily cap. The resulting 0.87890625-second trial still violated the unchanged gravity-wave CFL limit. This was a native numerical-budget refusal, not the doubled CPU guard.

The corrected case uses the owning SYRUP wet-day test's existing controls: `max_retries: 30` and `max_steps: 2000000`. Its `max_dt_s: 3600`, `min_dt_s: 0.0009765625`, surface router, CFL, physical completion thresholds and all physical parameters remain unchanged. A real native CPU closed-pond test reproduced the original 13 rejections, then accepted a first fragment with 30 retries before the deliberately imposed one-step guard; the parent identity and clock remained unchanged. This fixture establishes the numerical correction, not full-day qualification by itself.

The fresh integrated attempt used idle **GPU 0**, UUID `GPU-5c8bd3d4-2885-82c6-a0f0-ad2b7f87b871`. GPU 3's later graphics allocation and unrelated jobs were preserved. The cold sealed CLI reused the existing MAPLE environments, immutable native sources and run-owned caches. No package installation, model-code change, physical-state reuse or restart from diagnostics occurred.

- UTC interval: November 28, 23:33:25 to November 29, 01:30:41.
- Wall time: **7,035.83 seconds (117.26 minutes)**; exit 0; worker reaped and gone.
- CPU guard: 7,200/7,220 seconds; wall guard: 7,320 seconds.
- Unchanged limits: 3 GiB host RSS, 5 GiB driver device memory, 4 GiB CuPy pool.
- Observed peaks: 1,106,690,048 bytes RSS and 969,932,800 bytes driver device memory.
- Source-lock SHA-256: `790b50210a49a277513df69809d666b647a4ada155437a32fe5330e62da6a5c6`.
- Input-manifest SHA-256: `225a0ba22876b78ec5375b3a4ca35d7be54e15a9794b6611088b53bf63488cc8`.

## Independent verification and limits

The independent local audit passed chronology, eight accepted days, both winds, the reduced-threshold case, genuine full-storm completion, finite/masked state, positive E/T, eight accepted plant withdrawals, one weekly growth update, recorded compiled-runtime identity, aggregate water closure and whole-class sediment closure using the native bounds.

| Check | Result |
| --- | --- |
| Aggregate water residual | `8.17e-14 m³`, within native bound `5.67e-4 m³` |
| Whole-class sediment residual | maximum absolute `1.68e-10 kg`, within native bound `4.05e-2 kg` |
| Evaporation / transpiration | `1.49980 / 6.18944 m³` |
| Biomass | `158.64663 → 158.84974 kg`; one native weekly update |
| Elapsed physical time | `692401.55 s`: eight nominal days plus `1201.55 s` of wind, rain and recession |

Events add physical elapsed time on top of nominal daily intervals, as the user explicitly selected; they can therefore make a nominal year longer than 365 elapsed days. E/T and growth remain interevent operations with no catch-up during transport. The biomass response is observed and is not a scientific acceptance threshold.

Real water inventories persist; no dry reset was used. The documented temporary dry-wind approximation still omits moisture suppression, including over wet or ponded cells. The user-approved `close_uphill_at_water_boundary` approximation closed five formerly declared faces in one native boundary update; it added no water/sediment exchange or elapsed time. The [SYRUP boundary follow-up](https://github.com/gregokin/SYRUP/blob/241c14fb8cb04bb74bce7775c090aeb04844424f/docs/subsurface_hydrology/masy_boundary_followup_20261124.md) remains open in its owning integration branch.

The computational result is limited to this small Dense CUDA case, source combination and inputs. It does not qualify large/windowed domains, other devices, scientific parameterizations, multi-year throughput, combined restart or migration. The wet-day path retains the existing native adaptive surface routing; its computational cost remains relevant for longer runs.

Source-only Claude diagnosis and correction review, the native CPU reproduction, and Codex's independent physical audit are archived in `agent_handoffs/tasks/poststorm_daily_cfl_20261128/`. The failed first attempt remains separately archived under `agent_handoffs/tasks/moab_240s_rain_20261128/`. Actual terrain, forcing payloads, simulation arrays and raw model logs stay local; publication contains source, documentation and selected qualification metadata.
