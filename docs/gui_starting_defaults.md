# MSL starting values

New cases open with editable, compatible starting inputs. Values are shown
normally in the forms; source labels and acknowledgement steps are unnecessary.
The source notes belong here. Existing saved cases and locks are not migrated.

## Soil and water

The initial profile is Jornada. An optional Soil profile reset can apply Jornada
or Moab to the current draft; it never saves or launches a simulation. Both
profiles have edges 0, 0.1, 0.2 and 0.3 m, three soil layers. Actual soil support
and hard-bed compatibility remain subject to native checks; a reset does not
resize layers to fit a shallower bed.

Jornada uses the user's selected November 22 SYRUP configuration: field capacity
0.10 in each layer, stress 0.30255, evaporation multiplier 1, the inherited joint
fit d=0.0010239461376024856 and its accepted harmonic interface conductivities.
Moab uses its own SR33 retention and conductivity values and stress 0.2017.
Neither profile mixes properties from the other site. Both use native
`tietjen_donor_depth` diffusion, open bottom drainage and gravity drainage.
The fitted dimensionless d is not substituted for diffusivity in m2/s.

The shared d/stress study fitted JORN and MOAB dry periods with evaporation
factor 1, transpiration off and the historical field capacities. Later JORN
field capacity/stress choices were user selections, not a refit. Moab SR33
field capacities are texture-derived rather than fitted coefficients. See
SYRUP docs/subsurface_hydrology/joint_d_stress_calibration/report.md,
jorn_defaults.md and jorn_dry_stress/report.md for the scientific context.

Starting initial moisture is set to the selected field capacity. This is an
explicit practical starting condition, not a fitted state or a sensor record.
A soil-profile reset replaces its soil parameters and initial moisture in the
draft; other documents remain unchanged. It does not disable transpiration or
change growing-plant event scheduling.

## Plants and geometry

The starter uses the existing native Jornada BOER/PROGLA species catalog and
native generation settings: grass cover 5%, shrub cover 10%, mean diameters
0.1 and 1 m respectively; standard deviations 0.02 and 0.1 m. The original
catalog's root fractions were defined over 0/20/50/120 cm. For these three
10 cm starter layers, the same already-adopted cumulative beta curves (0.977
and 0.983) are integrated over 0/10/20/30 cm and normalized to the modeled
30 cm. No growth, uptake or other response law is changed. These are editable
starter species/placement inputs, not a claim of calibrated plant traits.

The initial domain is 32 x 32 cells at 0.25 m, periodic sediment boundaries,
Closed surface edges, a 1 m allocated voxel column (native flat initial sediment thickness 0.5 m) and no fixed bed. The case
latitude starts at the Jornada reference value 32.590520 degrees and is
editable. Prescribed-plant modes retain their simple native plant object;
MAPLE–SYRUP has no plants. Growing modes have a complete catalog and generation
recipe with the matching three-layer root profile. Generating/selecting a new
plant layout remains an explicit zero-time authoring operation.

The wind process is explicitly `detachment_transport_deposition` (Reduced).
The starter uses MAPLE's documented aerodynamic entrainment and hop-transport
settings from config/templates/model.yaml: normalized excess shear, reference
rate 2e-4 kg/m2/s, median hop distance 0.3 m, geometric standard deviation 2 and
representative flight/impact speeds 3 m/s. These inputs configure the documented
aerodynamic source and complete hop table rather than an empty prescribed-source
table; native runtime qualification remains a separate check. Selecting Reduced
transport does not imply a fitted C/u*it closure. No calibrated result is
fabricated and no campaign starts during creation, save, validation or preview.
The existing native wind block begins with u*=0.6 m/s, direction 90 degrees and
duration 1 s. Users can edit it through normal controls.

## Reproduction and limits

Bundled starter parameter files are in src/masy/gui/data. Source identities at
selection time are listed below. Future native source updates require the
normal compatibility checks. Authoring validation and initial previews do not
establish full transport/growth, GPU or combined restart qualification. No such
model run is performed by this GUI revision.

### jorn

- source_file: `/home/okin/SYRUP/docs/subsurface_hydrology/jorn_fc_sensitivity/data/case_numba_fc10_s1p5.json`
- sha256: `027dfdd313c43646f46763da4fee8096454c511a356ebf57a911c22d9d546c9d`
- initial_theta: `Starter choice: initialize at the selected field capacity, not a fitted initial condition.`
- status: `Later selected JORN settings`

### moab

- source_file: `/home/okin/SYRUP/docs/subsurface_hydrology/jorn_dry_stress/data/case_MOAB2_C_s1.json`
- sha256: `ea11d42cd948a2ba616e1a40af44ade2bed4ba6ce8975a1cb1c178c81cd965cd`
- initial_theta: `Starter choice: initialize at the selected field capacity, not a fitted initial condition.`
- status: `MOAB SR33 profile and rounded historical evaporation-stress setting`

### leaf

- source_file: `/home/okin/MASY/agent_handoffs/tasks/msl_calibration_gui_20261222/leaf_worktree/cases/jornada_grass05_shrub10_256/species.json`
- sha256: `cbf916391d917007261fcdc7f2c088c6725d0401d1fc886ce8c8f87b1ee81416`
- root_fraction_mapping: `Reuses the source case cumulative curves beta=0.977 (BOER), beta=0.983 (PROGLA) over 0/10/20/30 cm, normalized to the modeled depth; no dynamic root law changed.`


## Authoritative versioned references

The JORN authority is SYRUP `cases/subsurface_validation/jorn_defaults.json`
(version1), documented in `docs/subsurface_hydrology/jorn_defaults.md`. Its
accepted-study source is commit99465040d947ec6ff377003a88f3b2636d923f15.
The source-case SHA027dfdd313c43646f46763da4fee8096454c511a356ebf57a911c22d9d546c9d
was checked against that authority when extracting the full hydraulic profile.
The distinction between selected settings and the earlier joint calibration is
retained; the sensitivity-file path below is supporting evidence, not a new
authority.

The LEAF reference is commit5b6ade5447ca5860fa19d1afd7a5448de292935e,
`cases/jornada_grass05_shrub10_256/species.json`. Its source root curves and
other traits are identified by that commit/path rather than by the temporary
worktree location. The MAPLE wind template reference is
commit2ff2477f558df85ca74cc347a3cd52bb1caf039f, `config/templates/model.yaml`.

The source paths listed above record the local extraction locations. They are
not runtime dependencies; the actual parameter JSON is bundled with MSL.

## New calibration requests

New request forms start with random seed0; standalone MATLAB turbulence starts
On and remains configurable. Saved older requests retain their own values.
The initial native threshold-wind grid (0.10,0.16,0.20,0.24m/s) and flux grid
(0.35,0.45,0.55,0.65m/s) come from the MAPLE command-reference example at
commit2ff2477f558df85ca74cc347a3cd52bb1caf039f. They are editable starting
sampling grids, not fitted thresholds or guarantees of applicability to every
grain mixture. Other native campaign/reference defaults retain their owning
API values. Standalone MATLAB starts with a threshold-search guess0.2m/s,
observation duration10s (the author's Earth-condition guidance begins at10s),
and the same flux sampling grid; timestep0.0075s and height spacing0.001m
retain the existing adapter settings. No COMSALT source is included in MSL.
A new calibration still requires an explicit Run action, a supported installed
engine and its genuine native preflight; creating/preparing a request runs
no reference model.

New calibration sampling values are marked as new-request suggestions separately
from native API defaults. They are populated only when a fresh form is created;
loading a historical request or omitting an API field does not add the suggested
values.
