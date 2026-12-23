/* MSL — curated one-sentence parameter explainers.
 * Keyed by "file|dotted.path" (list indices written as "[]", any single key
 * as "*"). Text was checked against the owning native sources supplied with
 * the task (syrup/subsurface.py soil_layers docstring and SoilLayers fields;
 * maple/core/parameters/*.py dataclasses and comments). An entry explains the
 * physical meaning only; it never states a default, a recommended value, or a
 * model behaviour the native source does not describe. Unknown fields fall
 * back to native help text supplied by /api/metadata (field.help / field.doc /
 * field.description) and otherwise show no explainer rather than a guess.
 * Plain data + one pure lookup function; no DOM, no network.
 */
'use strict';

(() => {
  const H = Object.create(null);
  const put = (keys, text) => { for (const k of [].concat(keys)) H[k] = text; };

  // ---------------- case.yaml: location, seed, grid ----------------
  put('case.yaml|location.latitude_deg', 'Geographic latitude of the case site in degrees, stored in the MAPLE case document.');
  put('case.yaml|seed', 'Integer seed of the random generator: the same inputs with the same seed reproduce the same native terrain and random realizations.');
  put('case.yaml|run_name', 'Name recorded for this native run in its outputs; it does not change any physics.');
  put('case.yaml|geometry.nx', 'Number of surface cells along x (east); the domain length in x is nx × dx.');
  put('case.yaml|geometry.ny', 'Number of surface cells along y (north); the domain length in y is ny × dy.');
  put('case.yaml|geometry.dx_m', 'Horizontal cell size along x in metres.');
  put('case.yaml|geometry.dy_m', 'Horizontal cell size along y in metres.');
  put('case.yaml|geometry.voxel_dz_m', 'Vertical thickness of one sediment voxel layer in metres; nz × dz is the height of the voxel column.');
  put('case.yaml|topography.nz', 'Number of vertical voxel levels allocated for this case (the native comment: "vertical voxel levels allocated for this case").');
  put('case.yaml|geometry.boundary_x', 'How sediment transport treats the domain edges normal to x (the native boundary kind; "prescribed" needs an inflow flux per grain class).');
  put('case.yaml|geometry.boundary_y', 'How sediment transport treats the domain edges normal to y (the native boundary kind; "prescribed" needs an inflow flux per grain class).');
  put(['case.yaml|geometry.boundary_x.kind', 'case.yaml|geometry.boundary_y.kind'], 'Native boundary kind for this pair of domain edges.');
  put(['case.yaml|geometry.boundary_x.inflow_flux_kg_m_s', 'case.yaml|geometry.boundary_y.inflow_flux_kg_m_s', 'case.yaml|geometry.boundary_x.inflow_flux_kg_m_s.*', 'case.yaml|geometry.boundary_y.inflow_flux_kg_m_s.*'],
    'Sediment mass entering through a prescribed boundary per metre of edge per second, for each grain class (kg/m/s, ≥ 0).');
  put('case.yaml|geometry.surface_edge_policy', 'How surface creep and avalanching treat the outer edges of the domain (native choice list).');

  // ---------------- case.yaml: topography ----------------
  put(['case.yaml|topography.base', 'case.yaml|topography.additional_bases[].base'], 'Shape of the initial bed surface; each form has its own parameter section (flat has none, imported reads an uploaded elevation source).');
  put('case.yaml|topography.additional_bases', 'Optional extra surface components summed onto the base surface.');
  put('case.yaml|topography.perturbation', 'Random roughness added to the generated surface (mandatory native section; its size and correlation are set below).');
  put('case.yaml|topography.perturbation.relief_m', 'Vertical size of the random surface perturbation in metres.');
  put('case.yaml|topography.perturbation.correlation_length_m', 'Horizontal distance over which the random perturbation stays correlated (isotropic), in metres.');
  put('case.yaml|topography.perturbation.correlation_length_x_m', 'Correlation distance of the random perturbation along x, in metres.');
  put('case.yaml|topography.perturbation.correlation_length_y_m', 'Correlation distance of the random perturbation along y, in metres.');
  const baseField = {
    height_m: 'Crest or peak height of this surface form above its surroundings, in metres.',
    amplitude_m: 'Half the crest-to-trough height of the sinusoidal surface, in metres.',
    wavelength_m: 'Horizontal repeat distance (crest to crest) of this surface form, in metres.',
    wavelength_x_m: 'Horizontal repeat distance of the surface along x, in metres.',
    wavelength_y_m: 'Horizontal repeat distance of the surface along y, in metres.',
    width_m: 'Horizontal width of this surface form, in metres.',
    orientation_deg_from_x: 'Direction of the form, in degrees measured from the x axis.',
    orientation_deg: 'Orientation angle in degrees.',
    asymmetry: 'Dimensionless asymmetry between the two flanks of the dune shape.',
    stoss_fraction: 'Fraction of each wavelength occupied by the gentle upwind (stoss) side.',
    brink_position_fraction: 'Position of the brink (slip-face top) as a fraction of the wavelength.',
    lee_angle_deg: 'Slope angle of the steep downwind (lee) face, in degrees.',
    base_radius_m: 'Radius of the cone at its base, in metres.',
    center_x_m: 'x coordinate of the form centre, in metres.',
    center_y_m: 'y coordinate of the form centre, in metres.',
    relief_m: 'Vertical relief (height range) of this surface form, in metres.',
    hurst_exponent: 'Hurst exponent of the fractal surface: higher values give smoother, more persistent relief.',
    plateau_fraction: 'Fraction of the wavelength occupied by the flat-topped plateau.',
    flat_fraction: 'Fraction of the wavelength occupied by flat ground between forms.',
    phase_deg: 'Phase shift of the sinusoid along its direction, in degrees.',
    correlation_length_m: 'Horizontal correlation distance of the rough surface, in metres.',
    correlation_length_x_m: 'Horizontal correlation distance along x, in metres.',
    correlation_length_y_m: 'Horizontal correlation distance along y, in metres.',
  };
  for (const [k, t] of Object.entries(baseField)) put([`case.yaml|topography.*.${k}`, `case.yaml|topography.additional_bases[].*.${k}`], t);

  // ---------------- case.yaml: sediment ----------------
  put('case.yaml|grain_classes', 'Sediment grain classes in native order; each class has an ID and physical properties.');
  put('case.yaml|grain_classes[].class_id', 'Unique name of this grain class, used as the key in mixture fractions and inflow fluxes.');
  put('case.yaml|grain_classes[].diameter_m', 'Representative grain diameter of this class (shown in µm, stored in metres).');
  put(['case.yaml|grain_classes[].particle_density_kg_m3', 'case.yaml|grain_classes[].density_kg_m3'], 'Particle (mineral) density of this grain class in kg/m³.');
  // Active layer: the fluid-threshold mixture rule combines per-class thresholds "in the active layer" (fluid_threshold.py).
  put('case.yaml|geometry.active_layer_thickness_m', 'Target thickness of the surface sediment inventory controlling entrainment; larger values make its composition change more slowly.');
  // numerics.py / case_initialization.py: a physical mass-significance threshold, distinct from authoring tolerances.
  put('model.yaml|numerics.mass_resolution_kg', 'Smallest mass change in kilograms that model bookkeeping treats as a resolved physical difference.');
  put('case.yaml|grain_classes[].is_aggregate', 'Marks this grain class as an aggregate rather than a primary particle.');
  put('model.yaml|particle_transport.routing_model', 'Selects how launched sediment is routed to landing positions.');
  put('model.yaml|particle_transport.hop_distance_distribution', 'Selects the probability distribution of particle hop distances.');
  put('model.yaml|particle_transport.quantile_bins', 'Number of deterministic weighted bins representing each grain class’s hop distribution.');
  put('model.yaml|particle_transport.max_active_cohorts', 'Maximum airborne cohort count supported by the flat mobile-state pool.');
  put('model.yaml|particle_transport.mobile_state_representation', 'Selects flat cohort storage or the native flight-time calendar representation.');
  put('model.yaml|particle_transport.direction_mode', 'Choose the regional wind direction or the local wind direction for particle routing.');
  put('model.yaml|particle_transport.hop_distance_by_class.*.median_hop_distance_m', 'Median distance in metres travelled in one hop by this grain class.');
  put('model.yaml|particle_transport.hop_distance_by_class.*.geometric_stddev', 'Geometric standard deviation controlling the spread of hop lengths for this grain class.');
  put('model.yaml|particle_transport.hop_distance_by_class.*.representative_flight_speed_m_s', 'Representative particle speed during flight, used with hop distance to set flight time.');
  put('model.yaml|particle_transport.hop_distance_by_class.*.representative_impact_speed_m_s', 'Representative particle speed when this grain class strikes the bed.');
  put('model.yaml|particle_transport.hop_distance_by_class.*.representative_impact_angle_from_horizontal_deg', 'Representative particle impact angle in degrees measured from the horizontal bed plane.');
  put(['case.yaml|grain_mixture.fractions', 'case.yaml|grain_mixture.fractions.*'], 'Share of each grain class in the initial bed mixture (dimensionless fraction).');
  put('case.yaml|stratigraphy.layers', 'Optional bed layers with their own grain-class fractions, stacked within the voxel column.');
  put('case.yaml|stratigraphy.layers[].thickness_m', 'Thickness of this stratigraphic layer in metres.');
  put('case.yaml|stratigraphy.layers[].fraction_of_column', 'Thickness of this layer expressed as a fraction of the voxel column.');
  put(['case.yaml|stratigraphy.layers[].fractions', 'case.yaml|stratigraphy.layers[].fractions.*'], 'Share of each grain class within this stratigraphic layer.');
  put('case.yaml|availability.global_available_fraction', 'Fraction of the bed surface material that is available for entrainment everywhere.');
  put('case.yaml|availability.available_fraction_by_class', 'Per-class fraction of bed material available for entrainment.');

  // ---------------- case.yaml: vegetation ----------------
  put('case.yaml|vegetation.source', 'Where the initial plant layout comes from (none, explicit objects, generated patterns, rasters or LEAF).');
  put('case.yaml|vegetation.plants', 'Explicit list of plants with position and size.');
  put(['case.yaml|vegetation.plants[].porosity', 'case.yaml|vegetation.*.porosity'], 'Optical/aerodynamic porosity of the plant canopy (fraction of open space wind can pass through).');
  put(['case.yaml|vegetation.plants[].drag_coefficient', 'case.yaml|vegetation.*.drag_coefficient'], 'Dimensionless drag coefficient of the plant elements acting on the wind.');
  put(['case.yaml|vegetation.plants[].orientation_deg', 'case.yaml|vegetation.*.orientation_deg'], 'Direction of the canopy’s semi-major axis in degrees clockwise from north; irrelevant for a circular canopy.');
  // case_initialization.py PlantSpec / PlantLatticeSpec.
  put('case.yaml|vegetation.plants[].x_m', 'Easting (m) of this plant’s canopy centre in the case domain.');
  put('case.yaml|vegetation.plants[].y_m', 'Northing (m) of this plant’s canopy centre in the case domain.');
  put(['case.yaml|vegetation.plants[].height_m', 'case.yaml|vegetation.*.height_m'], 'Canopy height of the plant in metres.');
  put(['case.yaml|vegetation.plants[].semi_major_m', 'case.yaml|vegetation.*.semi_major_m'], 'Half the longest horizontal width of the elliptical canopy, in metres (equal to semi_minor_m for a circle).');
  put(['case.yaml|vegetation.plants[].semi_minor_m', 'case.yaml|vegetation.*.semi_minor_m'], 'Half the shortest horizontal width of the elliptical canopy, in metres.');
  put('case.yaml|vegetation.*.spacing_x_m', 'Distance (m) between neighbouring plants of the regular lattice along x.');
  put('case.yaml|vegetation.*.spacing_y_m', 'Distance (m) between neighbouring plants of the regular lattice along y.');
  put(['case.yaml|vegetation.*.offset_x_m'], 'Shift of the generated plant pattern along x, in metres.');
  put(['case.yaml|vegetation.*.offset_y_m'], 'Shift of the generated plant pattern along y, in metres.');
  put(['case.yaml|vegetation.*.frontal_area_density'], 'Frontal plant area per unit volume of canopy, which sets the drag the plants exert.');

  // ---------------- water.yaml (SYRUP soil_layers) ----------------
  put('water.yaml|soil_layers.depth_edges_m', 'Depths of the soil-layer boundaries in metres, starting at 0 at the surface and strictly increasing; L layers need L + 1 edges.');
  put('water.yaml|soil_layers.theta_residual', 'Residual volumetric water content: water below this level cannot evaporate or diffuse out of the layer.');
  put('water.yaml|soil_layers.theta_field_capacity', 'Field-capacity water content: water above this level drains by gravity to the layer below.');
  put('water.yaml|soil_layers.theta_saturation', 'Saturated water content (pore volume): the most water a layer can hold; excess additions return to the surface.');
  put('water.yaml|soil_layers.diffusivity_m2_s', 'Soil-water diffusivity D (m²/s) for exchange between adjacent layers, per interface or one value for all (constant diffusion mode only).');
  put('water.yaml|soil_layers.theta_evaporation_stress', 'Water content of the top layer above which evaporation runs at its full rate; below it evaporation is reduced quadratically.');
  put('water.yaml|soil_layers.evaporation_factor', 'Non-negative multiplier on the potential evaporation rate of the top layer (1.2 is the native bare-upper-layer reference).');
  put('water.yaml|soil_layers.gravity_drainage', 'Whether water above field capacity drains downward between layers; off disables the whole drainage cascade.');
  put('water.yaml|soil_layers.bottom_drainage', 'Whether excess water leaves through the bottom of the profile ("open") or is kept inside the profile ("closed").');
  put('water.yaml|soil_layers.diffusion_mode', 'Diffusion law between layers: one common diffusivity per interface ("constant") or donor-thickness diffusivity from conductivity and a coefficient ("tietjen_donor_depth").');
  put('water.yaml|soil_layers.interface_conductivity_m_s', 'Hydraulic conductivity K (m/s) of each layer interface, used only in the tietjen_donor_depth diffusion mode.');
  put('water.yaml|soil_layers.diffusion_coefficient', 'Dimensionless calibrated coefficient d ≥ 0 that scales conductivity into diffusivity in the tietjen_donor_depth mode.');
  put('water.yaml|initial_theta', 'Starting volumetric water content of each soil layer (one value per layer).');
  put('water.yaml|profile', 'Water-profile adapter used for this document; the authoring adapter supports layered_subsurface.');

  // ---------------- model.yaml ----------------
  put('model.yaml|topographic_wind.update_policy.mode', 'When the terrain-steered wind field is recomputed as the surface changes during a run.');
  put('model.yaml|topographic_wind.update_policy.recompute_every_n_surface_changes', 'Recompute the topographic wind after this many surface changes.');
  put('model.yaml|topographic_wind.update_policy.max_elevation_change_since_recompute_m', 'Recompute the topographic wind once the surface has changed by more than this height (m) since the last recompute.');

  // ---------------- model.yaml: wind physics selection ----------------
  // aeolian_process_mode.py, detachment_source.py, aerodynamic_detachment.py.
  put('model.yaml|aeolian_process_mode.mode', 'The single selector of which aeolian transport pathway runs (detachment–transport–deposition, or coupled saltation with rebound, splash and wind–grain feedback).');
  put('model.yaml|detachment_source.mode', 'Which bed-entrainment (detachment) stage the case uses: externally prescribed lift-off rates, the threshold-driven aerodynamic launch law, or the reduced C/u*it law.');
  put('model.yaml|aerodynamic_detachment.law', 'Above-threshold launch-rate law of aerodynamic detachment; the implemented law scales a reference rate by the excess of (u*/u*t)² over 1.');
  put('model.yaml|aerodynamic_detachment.reference_rate_kg_m2_s', 'Areal detachment rate (kg/m²/s) the aerodynamic law gives when (u*/u*t)² − 1 equals 1; it must be a positive value when aerodynamic detachment is used.');
  put('model.yaml|aerodynamic_detachment.excess_exponent', 'Exponent on the excess-shear ratio of the aerodynamic launch law; values above 1 give a steeper above-threshold ramp.');
  // reduced_detachment.py
  put('model.yaml|reduced_detachment.coefficient_c', 'Dimensionless fitted coefficient C of the reduced flux law q = C (ρa/g) u*it (u*² − u*it²).');
  put('model.yaml|reduced_detachment.impact_threshold_m_s', 'Independently measured continuation ("impact") threshold friction velocity u*it in m/s — not a curve-fit intercept and never the fluid threshold.');
  put('model.yaml|reduced_detachment.activation_policy', 'Rule deciding which cells may source sediment: block initiation/continuation (inactive cells must also exceed the computed fluid threshold) or impact-only (any cell above u*it).');
  put('model.yaml|reduced_detachment.out_of_envelope_policy', 'What happens when an active cell’s shear lies outside the calibrated shear range: "reject" refuses, "warn" evaluates the law and records the excursion.');
  put('model.yaml|reduced_detachment.calibration_id', 'Identity of the calibration record the reduced coefficients were copied from (traceable origin of C and u*it).');
  put('model.yaml|reduced_detachment.calibration_schema', 'Schema version of the calibration record the reduced coefficients came from.');
  put('model.yaml|reduced_detachment.coefficient_c_range', 'Threshold-sensitivity range of C (refitted at the bracket endpoints), recorded as provenance and not used by the law.');
  put('model.yaml|reduced_detachment.impact_threshold_bracket_m_s', 'Measured sign-change interval bracketing u*it, recorded as provenance and not used by the law.');
  put('model.yaml|reduced_detachment.valid_shear_velocity_range_m_s', 'Friction-velocity interval (low, high in m/s) over which the flux curve was fitted, used to detect extrapolation.');

  // ---------------- model.yaml: fluid threshold (fluid_threshold.py) ----------------
  put('model.yaml|fluid_threshold', 'Settings of the computed bulk fluid threshold u*ft, the wind shear needed to initiate entrainment from a bare loose bed.');
  put('model.yaml|fluid_threshold.law', 'Dry threshold law; the implemented "shao_lu" form balances gravity against size-dependent interparticle cohesion.');
  put('model.yaml|fluid_threshold.air_density_kg_m3', 'Air density in kg/m³, uniform over the domain, used in the threshold force balance.');
  put('model.yaml|fluid_threshold.gravity_m_s2', 'Gravitational acceleration in m/s² used in the threshold force balance.');
  put('model.yaml|fluid_threshold.air_dynamic_viscosity_pa_s', 'Dynamic viscosity of air in Pa·s, a measured fluid property used to form the particle Reynolds number for grain drag.');
  put('model.yaml|fluid_threshold.aerodynamic_coefficient', 'Shao–Lu dimensionless coefficient A_N relating the force balance to the threshold friction velocity.');
  put('model.yaml|fluid_threshold.cohesion_parameter_kg_s2', 'Shao–Lu interparticle cohesion parameter γ in kg/s² (N/m); 0 gives the gravity-only limit.');
  put('model.yaml|fluid_threshold.bulk_mixture_rule', 'How per-class thresholds in the active layer combine into one bulk threshold per cell (exposed-area-weighted root mean square).');
  put('model.yaml|fluid_threshold.modifiers', 'Independently switchable environmental resistances that raise the fluid threshold.');
  put('model.yaml|fluid_threshold.modifiers.moisture_law', 'Law used for the soil-moisture increase of the fluid threshold when the moisture modifier is enabled.');
  put('model.yaml|fluid_threshold.modifiers.moisture_enabled', 'Whether soil moisture raises the fluid threshold.');
  put('model.yaml|fluid_threshold.modifiers.physical_crust_enabled', 'Whether a physical surface crust raises the fluid threshold.');
  put('model.yaml|fluid_threshold.modifiers.chemical_cementation_enabled', 'Whether chemical cementation of the bed raises the fluid threshold.');
  put('model.yaml|fluid_threshold.modifiers.biological_binding_enabled', 'Whether biological binding of the bed raises the fluid threshold.');

  // ---------------- model.yaml: topographic wind (topographic_wind.py) ----------------
  put('model.yaml|topographic_wind', 'FFT modification of the wind by terrain shape; every field is inert unless enabled.');
  put('model.yaml|topographic_wind.enabled', 'Whether the regional wind is modified by the terrain shape (FFT topographic wind).');
  put('model.yaml|topographic_wind.model', 'Transfer operator from terrain shape to wind speed-up; the implemented operator is Jackson–Hunt–Weng.');
  put('model.yaml|topographic_wind.aerodynamic_roughness_m', 'Aerodynamic roughness length z0 of the surface in metres, used by the topographic wind model.');
  put('model.yaml|topographic_wind.filter', 'Smoothing applied to the terrain before the wind response is computed.');
  put('model.yaml|topographic_wind.filter.kind', 'Shape of the terrain pre-filter; the implemented kernel is an isotropic Gaussian.');
  put('model.yaml|topographic_wind.filter.length_scale_m', 'Physical width (m) of the Gaussian terrain filter; 0 means no smoothing.');
  put('model.yaml|topographic_wind.spectral', 'Spectral handling of the terrain used for the wind response.');
  put('model.yaml|topographic_wind.spectral.low_wavenumber_policy', 'Treatment of the domain-mean terrain mode; "zero_mean" gives it zero wind perturbation.');
  put('model.yaml|topographic_wind.spectral.high_wavenumber_filter', 'Whether the filter length scale is actually applied when building the wind-input surface.');
  put('model.yaml|topographic_wind.cache_normalized_modifier', 'Whether the computed normalized wind modifier is cached and reused; off forces recomputation on every call (slower, same result).');
  put('model.yaml|topographic_wind.debugging', 'Debugging and sensitivity options; not for production runs.');
  put('model.yaml|topographic_wind.debugging.local_slope_mode', 'Debugging/sensitivity mode that uses local slope only instead of the FFT calculation; never a fallback.');
  put('model.yaml|topographic_wind.update_policy', 'When surface changes force the topographic wind to be recomputed (direction changes always force it).');

  // ---------------- wind.yaml: prescribed forcing record (wind_forcing.py) ----------------
  put('wind.yaml|wind_forcing', 'Prescribed regional wind forcing: an ordered list of constant-wind blocks.');
  put('wind.yaml|wind_forcing.blocks', 'Ordered piecewise-constant wind blocks; start and end times are derived from the durations, never entered.');
  put('wind.yaml|wind_forcing.blocks[].shear_velocity_m_s', 'Regional friction (shear) velocity u* in m/s held for this block — not ordinary wind speed.');
  put('wind.yaml|wind_forcing.blocks[].direction_deg', 'Direction of this block’s wind in degrees clockwise from north.');
  put('wind.yaml|wind_forcing.blocks[].duration_s', 'How long this block’s constant wind is held, in seconds.');

  // ---------------- coupling.yaml (coupling_controls.py) ----------------
  put('coupling.yaml|wind_soil_water_policy', 'Whether completed wind leaves SYRUP soil water untouched ("preserve") or removes the water of the net-eroded top strip ("remove_net_erosion").');

  // ---------------- case.yaml: fixed base (fixed_base.py) ----------------
  put('case.yaml|fixed_base', 'Fixed, nonerodible base beneath the sediment column that limits erosion.');
  put('case.yaml|fixed_base.sediment_input', 'Whether the case topography gives sediment thickness above the base ("thickness") or the total world surface ("total_surface").');
  put('case.yaml|fixed_base.planar.angle_deg', 'Inclination of the planar hard bed in degrees.');
  put('case.yaml|fixed_base.planar.upslope_azimuth_deg', 'Compass bearing (clockwise from north) toward which the planar hard bed rises.');
  put('case.yaml|fixed_base.planar.elevation_at_domain_center_m', 'Elevation of the planar hard bed at the domain centre, in metres.');
  put('case.yaml|fixed_base.elevation_m.uniform.value', 'Constant elevation (datum) of the hard bed, in metres.');
  put('case.yaml|fixed_base.elevation_m.imported.source.path', 'Uploaded raster file providing the hard-bed elevation.');

  // ---------------- case.yaml: imported rasters ----------------
  const src = {
    path: 'Uploaded original source file the raster is read from; generation always re-reads this original.',
    format: 'File format of the uploaded raster source.',
    row_order: 'Order of rows in the source raster (which edge the first row lies on).',
    horizontal_units: 'Units of the horizontal coordinates and cell size in the source raster.',
    value_kind: 'Physical kind of the raster values (for example a length/elevation), which fixes the allowed value units.',
    value_units: 'Units of the raster values, chosen from the units allowed for the value kind.',
    nodata: 'Value in the source raster that marks missing cells.',
  };
  for (const [k, t] of Object.entries(src)) put([`case.yaml|import.*.source.${k}`, `case.yaml|fixed_base.elevation_m.imported.source.${k}`], t);
  put(['case.yaml|import.elevation.transforms', 'case.yaml|fixed_base.elevation_m.imported.transforms'], 'Ordered processing steps applied to the original source raster before use.');

  // ---------------- slope.yaml (regional_slope.py) ----------------
  put('slope.yaml|terrain.source', 'Regional reference plane: the input terrain’s own fitted plane ("fit_initial") or an authored replacement plane ("specified").');
  put('slope.yaml|terrain.angle_deg', 'Inclination (degrees) of the specified regional plane; 0 flattens it while keeping residual relief.');
  put('slope.yaml|terrain.upslope_azimuth_deg', 'Compass bearing (clockwise from north) toward which the regional plane rises.');
  put('slope.yaml|terrain.fit_region', 'Which cells the regional plane fit uses: the outer boundary band or all cells.');
  put('slope.yaml|terrain.fit_boundary_width_m', 'Width (m) of the edge band used for a boundary plane fit; unset uses the single outer ring.');
  put('slope.yaml|position.distance_to_toe_m', 'Horizontal distance (m) from the domain’s lower edge to the idealized slope toe.');
  put('slope.yaml|position.distance_to_crest_m', 'Horizontal distance (m) from the domain’s upper edge to the idealized slope crest.');
  put('slope.yaml|wind.log_profile.reference_height_m', 'Reference height (m) normal to the bed for the logarithmic wind-profile bridge.');
  put('slope.yaml|wind.log_profile.roughness_m', 'Constant aerodynamic roughness z0 (m) of the regional and residual wind chain.');
  // Real document paths (slope.yaml's sole top-level key is regional_slope).
  const RS = 'slope.yaml|regional_slope';
  put(RS, 'Optional regional-slope settings; an absent file or enabled: false changes nothing, while the runtime route uses them for the aerodynamic reference and edges.');
  put(`${RS}.enabled`, 'Turns the regional-slope reference on; when false the whole file is the native no-op (every value is still validated).');
  put(`${RS}.terrain`, 'Which frozen reference plane is used and which cells it is fitted to.');
  put(`${RS}.terrain.source`, 'Reference plane: fitted once to the initial terrain ("fit_initial", nothing physical changes) or an authored replacement plane ("specified", a new initial condition).');
  put(`${RS}.terrain.angle_deg`, 'Inclination in degrees of a "specified" regional plane (0 to below 90); it must not be authored with "fit_initial".');
  put(`${RS}.terrain.upslope_azimuth_deg`, 'Compass bearing (clockwise from north) toward which a "specified" regional plane rises; it must not be authored with "fit_initial".');
  put(`${RS}.terrain.fit_region`, 'Cells used for the one-time plane fit: only the outer boundary of the domain ("boundary") or every cell ("all_cells").');
  put(`${RS}.terrain.fit_boundary_width_m`, 'Width in metres of the edge band used by a "boundary" fit; leave it unset to use the single outer ring of cells.');
  put(`${RS}.position`, 'Virtual distances to the idealized slope toe and crest outside the domain; they never add landscape cells.');
  put(`${RS}.position.distance_to_toe_m`, 'Horizontal distance in metres from the domain’s lower edge to the idealized slope toe (0 flattens immediately outside that edge).');
  put(`${RS}.position.distance_to_crest_m`, 'Horizontal distance in metres from the domain’s upper edge to the idealized slope crest (0 flattens immediately outside that edge).');
  put(`${RS}.regional_wind`, 'Regional wind provider family and the logarithmic profile that sets the one aerodynamic roughness of an enabled case.');
  put(`${RS}.regional_wind.method`, 'Regional wind provider family (native choice list); it applies no speed correction under the flat_reference_residual reference.');
  put(`${RS}.regional_wind.log_profile`, 'Neutral logarithmic wind-profile bridge: reference height and roughness, with 0 < roughness < reference height.');
  put(`${RS}.regional_wind.log_profile.reference_height_m`, 'Reference height in metres, normal to the bed, of the logarithmic wind-profile bridge; it must exceed the roughness.');
  put(`${RS}.regional_wind.log_profile.roughness_m`, 'The one constant aerodynamic roughness z0 in metres for the whole wind chain of an enabled case; an explicit model.yaml value may only repeat it.');
  put(`${RS}.runtime`, 'Opt-in controls of the experimental regional runtime route: reference, aerodynamic edges and padding.');
  put(`${RS}.runtime.enabled`, 'Requests the experimental regional runtime route; it needs regional_slope.enabled to be true as well.');
  put(`${RS}.runtime.aerodynamic_reference`, 'Wind reference: "regional_provider" (regional speed provider on the plane) or "flat_reference_residual" (wind on the residual after subtracting the frozen plane, with no regional speed correction).');
  put(`${RS}.runtime.physical_edge_policy`, 'Aerodynamic edges only: follow the sediment boundary kinds ("follow_transport") or treat every periodic axis as an open support edge for the wind ("open_support"); the sediment domain is unchanged.');
  put(`${RS}.runtime.padding_method`, 'How the residual is extended across the padding strips of the wind grid: one continuous cubic bridge ("periodic_hermite") or the legacy tapered edge continuation ("raised_cosine").');
  put(`${RS}.runtime.aerodynamic_padding_m`, 'Aerodynamic margin in metres on every side of both wind axes, rounded up to whole cells; do not author it together with the cell count (if neither is set, an enabled runtime uses 16 m).');
  put(`${RS}.runtime.aerodynamic_padding_cells`, 'Aerodynamic margin as a whole number of cells per side (both wind axes under open_support, otherwise nonperiodic axes only); do not author it together with metres.');

  // ---------------- GUI recipe controls (not native documents) ----------------
  // Plant designer -> native LEAF generation config (leaf/initialization.py).
  put('leaf-generation|seed', 'Seed of the LEAF random generator: the same seed, recipe and catalog reproduce the same layout.');
  put('leaf-generation|overlap', 'Whether canopies of generated plants may overlap ("allowed": independent centres) or not ("disallowed": large-canopy-first exclusion placement).');
  put('leaf-generation|species.*.target_cover', 'Target fraction of the domain covered by this species’ canopies (union of crowns), entered in percent.');
  put('leaf-generation|species.*.diameter_mean_m', 'Mean canopy diameter (m) of the lognormal diameter distribution of this species.');
  put('leaf-generation|species.*.diameter_std_m', 'Standard deviation (m) of the canopy diameter distribution; 0 gives every plant the mean diameter.');
  put('leaf-generation|species.*.enabled', 'Whether this species is generated in the layout.');
  put('leaf-generation|cover_tolerance', 'Accepted absolute difference between measured and target cover before plant counts stop being corrected.');
  put('leaf-generation|cover_subsamples', 'Subdivisions per grid cell of the raster used to measure canopy cover (finer measurement, more memory).');
  put('leaf-generation|max_iterations', 'Maximum number of count corrections toward the target cover before generation fails.');
  put('leaf-generation|limits.max_plants', 'Upper bound on the total number of generated plants, checked before sampling.');
  put('leaf-generation|limits.max_attempts', 'Upper bound on centre proposals for no-overlap placement over the whole generation.');
  put('leaf-generation|limits.max_cover_cells', 'Upper bound on cells of the cover-measurement raster.');
  put('leaf-generation|limits.max_cover_bytes', 'Upper bound on memory (bytes) of the cover-measurement raster.');
  put('leaf-generation|limits.max_working_bytes', 'Upper bound on working memory (bytes) used during generation.');
  put('leaf-generation|edge_buffer.enabled', 'Whether every generated crown is kept entirely inside an inset from each non-periodic domain edge.');
  put('leaf-generation|edge_buffer.distance_m', 'Inset (m) from each non-periodic edge that whole crowns must stay inside; 0 keeps crowns inside the domain.');
  put('leaf-generation|catalog', 'Native LEAF species catalog whose species and traits the layout is generated from.');

  // ---------------- leaf.yaml: population (LEAF generation config, leaf/initialization.py + state.Domain) ----------------
  put('leaf.yaml|population', 'LEAF generation recipe for the initial plants: grid, seed, per-species cover and size, and bounds.');
  put('leaf.yaml|population.domain', 'Grid the plant layout is generated on; native validation requires it to match the MAPLE grid, origin and periodic axes.');
  put('leaf.yaml|population.domain.nx', 'Number of grid cells along x of the plant generation grid (must equal MAPLE geometry.nx).');
  put('leaf.yaml|population.domain.ny', 'Number of grid cells along y of the plant generation grid (must equal MAPLE geometry.ny).');
  put('leaf.yaml|population.domain.dx_m', 'Cell size (m) along x of the plant generation grid; it also sets the cover-measurement raster resolution.');
  put('leaf.yaml|population.domain.dy_m', 'Cell size (m) along y of the plant generation grid; when absent LEAF uses dx_m.');
  put(['leaf.yaml|population.domain.origin_x_m', 'leaf.yaml|population.domain.origin_y_m'], 'Landscape coordinate (m) of the grid’s south-west corner; plant positions are reported relative to it.');
  put('leaf.yaml|population.domain.periodic', 'Pair [x, y] of true/false: a periodic axis wraps canopies and spacing across opposite edges; absent means both axes are closed.');
  put(['leaf.yaml|population.domain.edges', 'leaf.yaml|population.domain.cell_sampling', 'leaf.yaml|population.domain.axes', 'leaf.yaml|population.domain.coordinate_frame'],
    'Descriptive LEAF convention text; when present it must agree with the declared periodic axes.');
  put('leaf.yaml|population.seed', 'Seed of the LEAF random generator: the same seed, recipe and catalog reproduce the same layout.');
  put('leaf.yaml|population.overlap', 'Whether canopies may overlap ("allowed": independent uniform centres) or not ("disallowed": large-canopy-first exclusion placement).');
  put('leaf.yaml|population.cover_definition', 'How cover is measured: the per-species union of projected crowns over the domain.');
  put('leaf.yaml|population.cover_tolerance', 'Accepted absolute difference between measured and target cover before plant counts stop being corrected (must be positive).');
  put('leaf.yaml|population.cover_subsamples', 'Subdivisions per grid cell of the raster used to measure canopy cover.');
  put('leaf.yaml|population.max_iterations', 'Maximum number of count corrections toward the target cover before generation fails.');
  put('leaf.yaml|population.time_days', 'Model time (days) stamped on the generated initial population.');
  put('leaf.yaml|population.species', 'Per-species generation targets, keyed by species ID from the catalog.');
  put('leaf.yaml|population.species.*.target_cover', 'Target fraction of the domain covered by this species’ canopies (union of crowns), from 0 up to but not including 1.');
  put('leaf.yaml|population.species.*.diameter_mean_m', 'Mean canopy diameter (m) of this species’ lognormal diameter distribution; biomass follows from it through the species allometry.');
  put('leaf.yaml|population.species.*.diameter_std_m', 'Standard deviation (m) of the canopy diameter distribution; 0 gives every plant the mean diameter.');
  put('leaf.yaml|population.species.*.initial_age_days', 'Initial age rule; when absent ages are drawn uniformly between 0 and the species’ life expectancy.');
  put('leaf.yaml|population.limits', 'Explicit bounds checked before sampling or allocation; generation fails rather than exceeding them.');
  put('leaf.yaml|population.limits.max_plants', 'Upper bound on the total number of generated plants.');
  put('leaf.yaml|population.limits.max_attempts', 'Upper bound on centre proposals for no-overlap placement over the whole generation.');
  put('leaf.yaml|population.limits.max_cover_cells', 'Upper bound on cells of the cover-measurement raster.');
  put('leaf.yaml|population.limits.max_cover_bytes', 'Upper bound on memory (bytes) of the cover-measurement raster.');
  put('leaf.yaml|population.limits.max_working_bytes', 'Upper bound on working memory (bytes) used during generation.');
  put('leaf.yaml|population.edge_buffer', 'Optional inset keeping whole crowns away from non-periodic domain edges.');
  put('leaf.yaml|population.edge_buffer.enabled', 'Whether every generated crown is kept entirely inside an inset from each non-periodic domain edge.');
  put('leaf.yaml|population.edge_buffer.distance_m', 'Inset (m) from each non-periodic edge that whole crowns must stay inside; 0 keeps crowns inside the domain.');

  // ---------------- leaf.yaml: species catalog (leaf/traits.py, growth.py, recruitment.py, demography.py, disturbance.py) ----------------
  const SP = 'leaf.yaml|species_catalog.species.*';
  put('leaf.yaml|species_catalog', 'Native LEAF species catalog: per-species allometry, roots, growth, water use, reproduction, mortality and disturbance traits.');
  put('leaf.yaml|species_catalog.root_layers', 'Number of soil layers each species’ root layer_fractions list is given for.');
  put('leaf.yaml|species_catalog.catalog_id', 'Identifier of this species catalog, recorded with generated populations.');
  put('leaf.yaml|species_catalog.units', 'Fixed catalog unit declaration (biomass kg, length m, time days).');
  put(`${SP}.functional_type`, 'Plant functional type label of this species (for example shrub or perennial bunchgrass).');
  put(`${SP}.allometry.model`, 'Allometry form; power_law_v1 gives diameter and height as power laws of dry aboveground biomass.');
  put(`${SP}.allometry.diameter.a`, 'Coefficient a of canopy diameter_m = a × B^b (B = dry aboveground biomass in kg).');
  put(`${SP}.allometry.diameter.b`, 'Exponent b of canopy diameter_m = a × B^b; positive, so diameter grows with biomass.');
  put(`${SP}.allometry.height.a`, 'Coefficient a of height_m = a × B^b (B = dry aboveground biomass in kg).');
  put(`${SP}.allometry.height.b`, 'Exponent b of height_m = a × B^b; positive, so height grows with biomass.');
  put(`${SP}.roots.lateral_radius_multiplier`, 'Root-zone radius as a multiple of the canopy radius.');
  put(`${SP}.roots.layer_fractions`, 'Share of the root system in each soil layer (one value per layer, summing to 1).');
  put(`${SP}.porosity.value`, 'Constant optical/aerodynamic canopy porosity (0–1) handed to MAPLE wind; LEAF ecology does not read it.');
  put(`${SP}.life_expectancy.mean`, 'Nominal mean life expectancy; it bounds the default initial-age draw and is not a death age.');
  put(`${SP}.life_expectancy.unit`, 'Unit of the life expectancy (days, or years of 365 days).');
  put(['growth', 'water_use', 'reproduction', 'mortality', 'disturbance'].map((s) => `${SP}.${s}.law`), 'Native LEAF law for this process; null or "unimplemented" makes the process inactive for the species.');
  const G = `${SP}.growth.traits`;
  put(`${G}.mature_biomass_kg`, 'Mature dry aboveground biomass (kg) that sets the plant’s relative size in the growth law.');
  put(`${G}.intrinsic_rate_per_year`, 'Intrinsic aboveground growth rate per year of the STEPWAT-style growth law (0–1).');
  put(`${G}.biomass_support_kg_year_per_m3`, 'Dry aboveground biomass supported per cubic metre of water (kg·year/m³); a support balance, not a production yield.');
  put(`${G}.live_fraction`, 'Fraction of aboveground biomass that is live and transpiring.');
  put(`${G}.extra_growth_rate_per_year`, 'Rate (per year, 0–1) of seasonal extra growth added on top of normal growth.');
  put(`${G}.monthly_activity`, 'Twelve activity levels (0–1, January to December) that scale water demand and growth through the year.');
  put(`${G}.temperature_min_c`, 'Cardinal minimum temperature (°C) below which the temperature factor of demand and growth is zero.');
  put(`${G}.temperature_opt_c`, 'Cardinal optimum temperature (°C) at which the temperature factor of demand and growth is largest.');
  put(`${G}.temperature_max_c`, 'Cardinal maximum temperature (°C) above which the temperature factor of demand and growth is zero.');
  const W = `${SP}.water_use.traits`;
  put(`${W}.demand_m3_per_kg_day`, 'Water demand (m³) per kg of standing dry aboveground biomass per day at the reference PET.');
  put(`${W}.reference_pet_mm_per_day`, 'Potential evapotranspiration (mm/day) at which the biomass-specific demand coefficient applies; demand scales with PET over it.');
  put(`${W}.transpiration_coefficient`, 'Multiplier of canopy area × PET that gives the canopy water demand (canopy_pet_v1 law).');
  const RS = `${SP}.reproduction.traits.seed`;
  put(`${RS}.establishment_probability`, 'Probability (per ecological patch, species and annual opportunity) that seedlings establish.');
  put(`${RS}.max_recruits_per_patch`, 'Largest number of seedlings placed in a patch after a successful trial (uniform 1 to this value).');
  put(`${RS}.initial_agb_dry_kg`, 'Dry aboveground biomass (kg) of each new seedling, credited at establishment.');
  put(`${RS}.initial_seasonal_fraction`, 'Fraction of a seedling’s biomass counted as seasonal biomass at establishment.');
  const RC = `${SP}.reproduction.traits.clonal`;
  put(`${RC}.min_age_days`, 'Minimum parent age (days) for producing vegetative daughters.');
  put(`${RC}.min_agb_dry_kg`, 'Minimum parent dry aboveground biomass (kg) for producing vegetative daughters.');
  put(`${RC}.probability`, 'Probability per eligible live parent and annual opportunity of producing daughters.');
  put(`${RC}.max_daughters_per_parent`, 'Largest number of daughters a parent requests after a success (uniform 1 to this value).');
  put(`${RC}.initial_agb_dry_kg`, 'Dry aboveground biomass (kg) of each daughter, transferred from the parent.');
  put(`${RC}.max_donation_fraction`, 'Largest fraction of the parent’s biomass that may be donated to daughters in one opportunity.');
  put(`${RC}.dispersal_radius_m`, 'Radius (m) of the disk around the parent within which daughter positions are drawn uniformly.');
  put(`${RC}.max_attempts_per_daughter`, 'Number of position draws allowed per daughter before it is not placed.');
  const M = `${SP}.mortality.traits`;
  put(`${M}.age_hazard.weibull_shape`, 'Shape of the Weibull cumulative age hazard (a/365/scale)^shape.');
  put(`${M}.age_hazard.weibull_scale_years`, 'Scale (years) of the Weibull cumulative age hazard.');
  put(`${M}.background_hazard_per_year`, 'Constant annual death hazard applied in addition to the age hazard.');
  put(`${M}.stress.metric`, 'Annual stress diagnostic: actual/required water support ("support_ratio") or actual/planned growth ("growth_ratio").');
  put(`${M}.stress.low_threshold`, 'Ratio below which a year counts as low (stress counter up); otherwise the counter goes down.');
  put(`${M}.stress.exempt_until_age_days`, 'Age (days) up to which a plant is exempt from the stress counter.');
  put(`${M}.stress.limit_years`, 'Stress-counter value at or above which a low year becomes a stressed year.');
  put(`${M}.stress.counter_cap_years`, 'Largest value the stress counter can reach.');
  put(`${M}.stress.mortality_probability`, 'Probability that a plant dies in a stressed year.');
  put(`${M}.stress.biomass_loss_fraction`, 'Fraction of biomass a stressed plant loses when it survives.');
  const D = `${SP}.disturbance.traits`;
  put([`${D}.burial.increment_basis`, `${D}.exposure.increment_basis`], 'Whether injury responds to the net surface change of an event or its gross deposition/erosion.');
  put(`${D}.burial.scale`, 'Unit of burial thresholds: metres, or a fraction of plant height.');
  put([`${D}.burial.injury_threshold`, `${D}.abrasion.injury_threshold`], 'Event increment at which injury starts (in the mechanism’s scale or dose unit).');
  put([`${D}.burial.injury_saturation`, `${D}.abrasion.injury_saturation`], 'Event increment at which injury reaches its maximum fraction.');
  put(`${D}.exposure.injury_threshold_m`, 'Event erosion (m) at which exposure injury starts.');
  put(`${D}.exposure.injury_saturation_m`, 'Event erosion (m) at which exposure injury reaches its maximum fraction.');
  put([`${D}.burial.max_injury_fraction`, `${D}.exposure.max_injury_fraction`, `${D}.abrasion.max_injury_fraction`], 'Fraction of dry aboveground biomass lost at saturation (0 up to but not including 1).');
  put([`${D}.burial.curve`, `${D}.exposure.curve`, `${D}.abrasion.curve`], 'Shape of the injury ramp between threshold and saturation (linear or smoothstep).');
  put([`${D}.burial.lethal_depth_m`, `${D}.exposure.lethal_depth_m`], 'Absolute burial/exposure depth (m) at which the plant dies standing; null disables.');
  put(`${D}.burial.lethal_height_fraction`, 'Absolute burial as a fraction of plant height at which the plant dies standing; null disables.');
  put(`${D}.exposure.dislodgement_depth_m`, 'Absolute exposure depth (m) at which the plant is removed; null disables.');
  put(`${D}.abrasion`, 'Abrasion response; null keeps it off (transport flux is never converted to a dose).');

  // Calibration request grains (reduced_detachment.py CalibratedGrain).
  put('calibration-grain|class_id', 'Name of the grain class in the calibrated mixture.');
  put('calibration-grain|diameter_um', 'Grain diameter of this class in micrometres (stored natively in metres).');
  put('calibration-grain|particle_density_kg_m3', 'Particle (mineral) density of this grain class in kg/m³.');
  put('calibration-grain|mass_fraction', 'This class’s share of the calibrated mixture by mass; the shares must sum to 1.');
  // Scheduler (masy.dense_schedule.v1 via schedules.py; wind_forcing.py conventions).
  put('schedule|wind.duration_s', 'How long this wind event’s constant forcing is applied, in seconds.');
  put('schedule|wind.shear_velocity_m_s', 'Regional friction velocity u* (m/s) of this wind event — not ordinary wind speed.');
  put('schedule|wind.direction_deg_cw_from_north', 'Direction of this wind event in degrees clockwise from north.');
  put('schedule|rain.recession_guard_s', 'Finite time limit (s) after rainfall ends for water recession; a failure guard, not a planned event duration.');
  put('schedule|rain.intervals[].duration_s', 'Duration (s) of this constant-intensity rain interval.');
  put('schedule|rain.intervals[].intensity_mm_h', 'Rainfall intensity (mm/h) held during this interval.');
  put('schedule|name', 'Name of the saved schedule in the worker library.');

  // Native-text fallback key names from metadata descriptions.
  const NATIVE_KEYS = ['help', 'doc', 'description', 'comment'];

  function normalize(path) {
    return (path || []).map((p) => (typeof p === 'number' || /^\d+$/.test(String(p)) ? '[]' : String(p)))
      .join('.').replace(/\.\[\]/g, '[]');
  }
  function candidates(norm) {
    const segs = norm.split('.');
    const out = [norm];
    // One wildcard segment at a time (e.g. topography.<base>.height_m).
    for (let i = 0; i < segs.length; i++) {
      const s = segs.slice(); s[i] = s[i].endsWith('[]') ? s[i] : '*'; out.push(s.join('.'));
    }
    return out;
  }
  function firstSentence(text) {
    // Native comment text may still carry a Sphinx "#:" / ":" marker.
    const s = String(text).replace(/\s+/g, ' ').trim().replace(/^#?:\s*/, '');
    if (!s) return null;
    const m = /^(.{12,}?[.!?])(\s|$)/.exec(s);
    return m ? m[1] : s;
  }
  // lookup(file, path[], field?) -> one-sentence explainer or null.
  function lookup(file, path, field) {
    const norm = normalize(path);
    for (const c of candidates(norm)) {
      const t = H[`${file}|${c}`];
      if (t) return t;
    }
    if (field && typeof field === 'object') {
      for (const k of NATIVE_KEYS) if (typeof field[k] === 'string' && field[k].trim()) return firstSentence(field[k]);
    }
    return null;
  }

  // Import transform steps (names listed in fixed_base.py's qualified and
  // refused transform sets). Step text states only what the step name
  // denotes; a parameter's meaning comes from native registry text when the
  // worker supplies it, otherwise the gap is stated explicitly.
  const TRANSFORMS = {
    convert_units: 'Converts the raster values from their source units.',
    datum_offset: 'Shifts all raster values by a constant vertical datum offset.',
    crop: 'Cuts the raster down to a sub-region.',
    mark_core: 'Marks a core region within the raster.',
    detrend: 'Removes a fitted trend (such as a plane) from the raster values.',
    pad: 'Extends the raster beyond its original edges using the chosen method.',
    despike: 'Removes isolated spike values from the raster.',
    gap_fill: 'Fills missing (nodata) cells of the raster.',
    filter_length_scale: 'Smooths the raster with a filter of a given length scale.',
    aggregate_conservative: 'Coarsens the raster by conservative aggregation of cells.',
    interpolate_refine: 'Refines the raster onto a finer grid by interpolation.',
    resample_to_domain: 'Resamples the raster onto the case grid.',
    rotate: 'Rotates the raster.',
    periodicize: 'Makes the raster continuous across opposite edges for periodic boundaries.',
  };
  function transformHelp(name, key, spec) {
    const step = TRANSFORMS[name] || null;
    if (key === undefined) {
      // Step-level native text (metadata.steps[step].help as a string, or a
      // description) is preferred over the name-level summary above.
      if (spec && typeof spec === 'object') {
        for (const t of [typeof spec.help === 'string' ? spec.help : null, spec.description, spec.doc,
          spec.help && typeof spec.help === 'object' ? (spec.help._step || spec.help.__step__ || null) : null]) {
          if (typeof t === 'string' && t.trim()) return firstSentence(t);
        }
      }
      return step;
    }
    if (spec && typeof spec === 'object') {
      for (const holder of [spec.help, spec.descriptions, spec.docs]) {
        if (holder && typeof holder === 'object' && typeof holder[key] === 'string' && holder[key].trim()) return firstSentence(holder[key]);
        // Per-parameter entries may also be objects with their own help/description text.
        const e = holder && typeof holder === 'object' ? holder[key] : null;
        if (e && typeof e === 'object') for (const t of [e.help, e.description, e.doc]) if (typeof t === 'string' && t.trim()) return firstSentence(t);
      }
      const p = (spec.optional && typeof spec.optional === 'object' && spec.optional[key]) || null;
      if (p && typeof p === 'object') for (const t of [p.help, p.description, p.doc]) if (typeof t === 'string' && t.trim()) return firstSentence(t);
    }
    return `Parameter “${key}” of the ${name} transform${step ? ` (${step.replace(/\.$/, '').toLowerCase()})` : ''}; the native transform registry supplied no further description.`;
  }

  window.MSL_PARAMETER_HELP = Object.freeze({ lookup, transformHelp });
})();
