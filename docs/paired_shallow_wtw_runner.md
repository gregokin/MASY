# Experimental shallow-cover wind–water–wind profile

Entry point: `masy.paired_shallow_wtw_runner:main`.
Profile: `masy.paired_shallow_wtw_runner.cuda.v1`.
Input schema: `masy.paired_bare_inputs.shallow_wtw.v1`.
The same exact three-event sequence as the full-soil WTW profile is required:
wind_1, water_1 (rain plus genuine recession), wind_2.

The input manifest's existing hydraulic controls are supplemented by this
explicit, hashed `controls.soil` selection:

```json
{
  "diffusion_mode": "constant",
  "diffusivity_source": "nominal_equal_layer_mapping",
  "bottom_drainage": "open_through_base",
  "exposed_bed_infiltration": "zero"
}
```

The user selected these assumptions for a bare 200 µm sand experiment beginning
with 5 cm over a fixed, nonerodible relief-following base. SYRUP owns actual
partial-layer capacities and all physical water updates. Its explicitly selected
new basal option drains water above field capacity as one-way accounted export
under remaining soil cover. Fully exposed base retains zero infiltration and
zero soil storage. Bottom water loss is distinct from surface outlet export;
it carries no sediment through the base. No groundwater return, new drainage
timescale or bare-bed permeability is introduced.

The new profile's `water.cumulative` summary distinguishes `drainage_m3` during
water occurrences from `geometry_change_bottom_export_m3` at event-boundary
refreshes and wind handoffs.
Their sum is `total_bottom_water_export_m3`. The native lifecycle ledger remains
the authority for both terms, including after restart; no extra debit is made.

Fixed diffusion coefficients retain the same nominal equal-10-cm-layer mapping
used by the comparison runs. That mapping is not generally equivalent to the
native donor-depth law where actual layers are partial. This approximation is
explicitly selected and recorded; soil storage still uses actual thickness.

The full-soil WTW and historical four-event profiles retain their existing
0.3 m initial and per-occurrence depth guards, default boundary meanings and
input schemas. The shallow profile checks finite, nonnegative active depth and
requires the explicit native boundary. Its profile, inputs, soil policy, native
configuration and immutable source lock are sealed in its restart identity.
An old-source or other-profile checkpoint cannot be rebound to it.

Source and physical qualification are separate. See the task's native
qualification receipt for executed backend, accounting and restart checks.
No field validation or general large-domain support is implied by this profile.
