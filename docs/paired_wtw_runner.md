# Three-event wind–water–wind CUDA profile

`masy.paired_wtw_runner:main` declares exactly three sequential events:
`wind_1`, `water_1`, `wind_2`. Water includes its actual native recession;
the terminal wind includes native airborne finalization, handoff and any
zero-rain capacity-return completion. There is no fourth event.

Use input schema `masy.paired_bare_inputs.wtw.v1` and sequence schema
`masy.bare_wind_water_wind_sequence.v1` together. The sequence retains the
existing explicit rainfall, chunk, diagnostic cadence and finite resource
controls. Its table is:

```csv
event_id,event_type,event_file
wind_1,wind,wind_1.yaml
water_1,water,
wind_2,wind,wind_2.yaml
```

Both wind records must be hashed in the manifest. Root `wind.yaml` and
`null.yaml` are rejected in this profile; the native case still has its
ordinary `case/wind.yaml`. The native hydraulic controls, including explicit
donor limiting, are the existing current-profile controls. The historical
four-event input/sequence schemas and default entry points retain four events.

Accepted-boundary checkpoints bind this profile, both schemas, the canonical
sequence hash, exact source/input identities and the full original accounting
epoch. The cursor is 0–3. A restart after `water_1` executes only `wind_2`;
the accepted terminal checkpoint has cursor 3. No active-event restart or
four-event checkpoint migration is introduced.

`controls/supervisor_wtw.py` loads the externally hash-pinned existing
per-event supervisor and changes only its process-local event roster. Its
resource, source, signal, clock and completion bodies remain the vendor's.
The unchanged production policy gives each event 40 hours. Guard configurations
must be frozen read-only in a private directory before launch; use separate
arguments for model file paths, and pin the adapter, vendor, launcher,
specification, immutable source lock and input manifest. A changed or mismatched
terminal receipt cannot establish accepted completion.

The scientific thin-soil choice remains separate from three-event scheduling.
This initial profile preserves the existing 0.3 m soil-depth guards and the
existing diffusion parameters. It therefore refuses a 5 cm coupled water
profile. A terrain-shaped fixed base with 5 cm of sediment can be authored and
initialized with native MAPLE independently; enabling its coupled water run
requires an explicit, separately reviewed shallow-soil treatment. Source and
metadata tests alone do not qualify native GPU execution or model science.
