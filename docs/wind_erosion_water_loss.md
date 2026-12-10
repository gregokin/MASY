# Optional wind erosion water loss

`masy.paired_shallow_wind_loss_wtw_runner:main` is a separate bare, shallow-soil wind–water–wind profile. Its runner profile is `masy.paired_shallow_wind_loss_wtw_runner.cuda.v1`; input manifests use `masy.paired_bare_inputs.shallow_wind_loss_wtw.v1`. The existing three-event sequence, event forcing, completion/recession, hydraulic settings and resource limits remain the selected native settings.

This is the same shallow bare CUDA experiment, with no plants, ET or growth. The existing constant-diffusion/partial-layer assumptions and scientific limitations remain; this option does not establish scientific validation of the vegetation or transport models.

The new manifest's `controls` requires the existing `friction_factor`, `hydraulics`, exact shallow `soil` controls and one explicit enum:

```json
"wind_soil_water_policy": "remove_net_erosion"
```

The other admitted value is `"preserve"`. Missing, boolean, unknown or sediment-cargo values are refused. The old shallow/full/current schemas retain their controls and reject the added option; the old native source pins are unchanged. This physical boundary policy is not a temporal header or a wind-forcing parameter.

SYRUP owns the option. `remove_net_erosion` calculates the loss at each **complete wind boundary**, from the net eroded surface strip and the pre-wind per-layer moisture. Deposition adds no water. It retains the existing floating survivor/reconciliation semantics; it does not introduce vertical profile advection. Water carried with sediment is explicitly **deferred**. MASY passes the enum at native initial-boundary creation and wind handoff and never computes or applies a water debit. The native WindContext binds the selected option and native staging refuses mismatches.

Wind still treats the surface as dry for entrainment, including wet or ponded cells. This option adds no moisture suppression, subsurface time step, transpiration, evaporation or growth during wind. Real surface/soil water remains under SYRUP authority. Any native capacity return still requires genuine recession before the accepted event checkpoint; a resource/error stop remains incomplete.

The new boundary loss is independent of the dry-wind approximation: it changes the native water inventory and accounting, and supplies no soil-moisture feedback to wind entrainment thresholds.

The owning lifetime `wind_erosion_loss_m3` is a separate water sink. MASY reports it separately from storm drainage, geometry-change bottom export and hydraulic outlet export. It is not sediment export: periodic transport can redistribute sediment within a domain and still produce loss at cells with net erosion. Native handoff receipts are audited in accepted order against the exact native lifetime scalar. Repeated reporting applies no operation.

The new family seals the enum, canonical policy record/hash, shallow soil policy, source/input/sequence identities and native WindContext. Each accepted-boundary restart also stores an exact scalar copy of the native wind-loss total as a consistency check. On restore it must match the native ledger and retained per-wind receipts. The scalar is never used to replay a debit or rerun an accepted event. Preserve mode has zero loss and keeps the old native missing-field vocabulary. An old checkpoint cannot silently select the new policy; no source/policy migration is provided.

The new native source pin is separate and explicitly binds the frozen owning SYRUP core package `39b04d8aaa829c9f8c72394540085f7927a17f646b6a5e1f58801c5af0396726`. This binds source bytes; independent physical acceptance is still pending. Public cold execution requires a new qualification whose explicit entrypoint roster contains `masy.paired_shallow_wind_loss_wtw_runner:main`; source/package/import guards remain. No MASY installation is required. CPU parser/accounting/API-mock tests establish wrapper contracts only. Genuine CUDA components, short native WTW, fresh native boundary restart equivalence and full-domain initial preflight must be qualified independently before a production run.
