"""Version-bound selection of authored case components, never physics/state replay."""
from __future__ import annotations

import copy

import yaml

from .documents import GuiError, canonical, files_checked, mode_checked, parse, references
from .store import digest


LANDSCAPE_KEYS = ("geometry", "grain_classes", "grain_mixture", "topography", "stratigraphy",
                  "threshold_modifiers", "sediment_availability", "fixed_base", "domain", "location")
IMPORT_LANDSCAPE = ("elevation", "sediment", "domain")
COMPONENTS = ("landscape", "soil", "plants", "wind_blocks", "schedule")


def _replace_section(target, donor, key):
    if key in donor:
        target[key] = copy.deepcopy(donor[key])
    else:
        target.pop(key, None)


def _rewrite(value, mapping):
    if isinstance(value, dict):
        return {key: mapping.get(item, item) if isinstance(item, str) and
                (key in ("path", "file", "filename") or key.endswith(("_path", "_file")))
                else _rewrite(item, mapping) for key, item in value.items()}
    if isinstance(value, list):
        return [_rewrite(v, mapping) for v in value]
    return value


def _frame(case):
    g = case.get("geometry", {})
    def boundary(v):
        return v.get("kind") if isinstance(v, dict) else v
    return [g.get(k) for k in ("nx", "ny", "dx_m", "dy_m")] + [boundary(g.get(k)) for k in ("boundary_x", "boundary_y")]


def preview(service, target_id, data):
    target = service.store.get(target_id)
    if type(data.get("base_revision")) is not int or target["revision"] != data["base_revision"]:
        raise GuiError("revision_conflict", "The target case changed. Save/reload before importing components.", 409)
    donor_revision = data.get("donor_revision")
    if type(donor_revision) is not int or donor_revision < 1:
        raise GuiError("donor_revision", "Select an exact saved source revision.")
    donor = service.store.get(data.get("donor_case_id"), donor_revision)
    selected = data.get("components")
    if (not isinstance(selected, list) or not selected or any(v not in COMPONENTS for v in selected)
            or len(set(selected)) != len(selected)):
        raise GuiError("components", "Select one or more distinct supported components.")
    td = {n: parse(t) for n, t in target["files"].items()}
    sd = {n: parse(t) for n, t in donor["files"].items()}
    tc, sc = td["case.yaml"], sd["case.yaml"]
    if "plants" in selected and mode_checked(target["mode"])["plants"] == "none":
        raise GuiError("component_mode", "MAPLE–SYRUP has no plants. Choose a plant-enabled mode before importing plants.")
    if "plants" in selected and "landscape" not in selected and _frame(tc) != _frame(sc):
        raise GuiError("component_geometry", "Plant source and target grids/boundaries differ. Import the matching landscape or explicitly align inputs first; no plants are resized or cropped.")
    changed = set()
    imported = {}
    # Namespace every donor asset, but copy only references actually present in
    # the selected component fragments (plus native CSV metadata companions).
    prefix = f"source/imports/{donor['id'][:12]}-r{donor['revision']}-{donor['revision_id'][:10]}/"
    mapping = {a["name"]: prefix + a["name"][len("source/"):] for a in donor["assets"]}
    if "landscape" in selected:
        fragment = {k: copy.deepcopy(sc[k]) for k in LANDSCAPE_KEYS if k in sc}
        fragment["import"] = {k: copy.deepcopy(sc.get("import", {})[k]) for k in IMPORT_LANDSCAPE if k in sc.get("import", {})}
        if tc.get("seed") != sc.get("seed"):
            policy = data.get("seed_policy")
            if policy not in ("donor", "target"):
                raise GuiError("component_seed", "Choose whether to use the donor's global case seed or regenerate the recipe with the target's seed. The global seed also affects other model randomness.")
            if policy == "donor":
                _replace_section(tc, sc, "seed")
        for key in LANDSCAPE_KEYS:
            _replace_section(tc, _rewrite(fragment, mapping), key)
        target_import = tc.setdefault("import", {})
        rewritten = _rewrite(fragment["import"], mapping)
        for key in IMPORT_LANDSCAPE:
            _replace_section(target_import, rewritten, key)
        if not target_import:
            tc.pop("import", None)
        if "slope.yaml" in sd:
            td["slope.yaml"] = copy.deepcopy(sd["slope.yaml"])
        else:
            td.pop("slope.yaml", None)
        changed.update(("case.yaml", "slope.yaml"))
        imported["landscape"] = fragment
    if "soil" in selected:
        if "water.yaml" not in sd:
            raise GuiError("component_missing", "The source case has no Soil & water document.")
        imported["soil"] = sd["water.yaml"]
        td["water.yaml"] = _rewrite(copy.deepcopy(sd["water.yaml"]), mapping)
        changed.add("water.yaml")
    if "plants" in selected:
        fragment = {"vegetation": copy.deepcopy(sc.get("vegetation", {"source": "none"})),
                    "import": {"vegetation": copy.deepcopy(sc["import"]["vegetation"])} if "vegetation" in sc.get("import", {}) else {}}
        rewritten = _rewrite(fragment, mapping)
        tc["vegetation"] = rewritten["vegetation"]
        imp = tc.setdefault("import", {})
        _replace_section(imp, rewritten["import"], "vegetation")
        if not imp:
            tc.pop("import", None)
        if "leaf.yaml" in sd:
            td["leaf.yaml"] = _rewrite(copy.deepcopy(sd["leaf.yaml"]), mapping)
            fragment["leaf"] = sd["leaf.yaml"]
        else:
            td.pop("leaf.yaml", None)
        changed.add("leaf.yaml")
        changed.add("case.yaml")
        imported["plants"] = fragment
    if "wind_blocks" in selected:
        source = sd.get("wind.yaml", {}).get("wind_forcing", {}).get("blocks", [])
        indices = data.get("wind_indices")
        if (not isinstance(indices, list) or not indices or len(set(indices)) != len(indices)
                or any(type(i) is not int or not 0 <= i < len(source) for i in indices)):
            raise GuiError("wind_indices", "Select distinct existing source wind-block indices.")
        blocks = td.setdefault("wind.yaml", {}).setdefault("wind_forcing", {}).setdefault("blocks", [])
        chosen = [copy.deepcopy(source[i]) for i in indices]
        strategy = data.get("wind_strategy")
        if strategy == "replace":
            blocks[:] = chosen
        elif strategy == "append":
            blocks.extend(chosen)
        elif strategy == "insert":
            at = data.get("wind_insert_index")
            if type(at) is not int or not 0 <= at <= len(blocks):
                raise GuiError("wind_position", "Choose an existing insertion position (including the end).")
            blocks[at:at] = chosen
        else:
            raise GuiError("wind_strategy", "Choose replace, append or insert for the selected wind blocks.")
        changed.add("wind.yaml")
    needed = set()
    for value in imported.values():
        needed.update(name for _, name in references({"component": value}))
    for name in list(needed):
        if name.lower().endswith(".csv"):
            companion = name[:-4] + ".metadata.json"
            if companion in mapping:
                needed.add(companion)
    assets = copy.deepcopy(target["assets"])
    names = {a["name"]: a["sha256"] for a in assets}
    for old in donor["assets"]:
        if old["name"] not in needed:
            continue
        payload = (service.store.root / "blobs" / old["sha256"]).read_bytes()
        if digest(payload) != old["sha256"] or len(payload) != old["bytes"]:
            raise GuiError("asset_changed", "An imported source asset changed; no preview can be accepted.", 409)
        new = {**old, "name": mapping[old["name"]]}
        if new["name"] in names:
            if names[new["name"]] != new["sha256"]:
                raise GuiError("asset_collision", "An imported asset name already has different content.", 409)
        else:
            assets.append(new)
            names[new["name"]] = new["sha256"]
    files = dict(target["files"])
    for name in changed:
        if name in td:
            files[name] = "# Imported case component; other inputs retained.\n" + yaml.safe_dump(td[name], sort_keys=False, allow_unicode=True)
        else:
            files.pop(name, None)
    files_checked(files, service.limits["max_document_bytes"])
    if len(assets) > service.limits["max_assets"] or sum(a["bytes"] for a in assets) > service.limits["max_case_asset_bytes"]:
        raise GuiError("asset_budget", "Imported components exceed the configured case asset allowance.", 413)
    candidate = {**target, "files": files, "assets": assets}
    if "schedule" in selected:
        from .schedules import import_case_schedule
        candidate["schedule_binding"] = import_case_schedule(service.store, target, donor, data)
    try:
        validation = service.native_case("validate", candidate)
    except GuiError as exc:
        validation = {"valid": False, "execution_ready": False, "source_identity": {},
                      "findings": [{"severity": "error", "field": "case.yaml", "message": exc.message}]}
    plan = {"target_id": target_id, "target_revision_id": target["revision_id"], "base_revision": target["revision"],
            "donor_id": donor["id"], "donor_revision": donor["revision"], "donor_revision_id": donor["revision_id"],
            "components": selected, "seed_policy": data.get("seed_policy"), "wind_indices": data.get("wind_indices"),
            "library_scope": service.library_scope, "files": files, "assets": assets,
            "schedule_binding": candidate.get("schedule_binding"), "validation": validation}
    plan["id"] = digest(canonical(plan))
    service.store.record("component_preview", plan)
    return {"preview_id": plan["id"], "target_revision": target["revision"], "source_revision": donor["revision"],
            "components": selected, "changed_documents": sorted(changed), "assets_added": len(assets) - len(target["assets"]),
            "validation": validation, "note": "Apply saves a new target revision. An incomplete native draft is still incomplete; no model is launched."}


def apply(service, target_id, data):
    plan = service.store.get_record("component_preview", data.get("preview_id"))
    if digest(canonical({k: v for k, v in plan.items() if k != "id"})) != plan["id"]:
        raise GuiError("component_preview", "The component preview changed.", 409)
    target = service.store.get(target_id)
    donor = service.store.get(plan["donor_id"], plan["donor_revision"])
    if (plan["target_id"] != target_id or plan["library_scope"] != service.library_scope
            or plan["target_revision_id"] != target["revision_id"] or donor["revision_id"] != plan["donor_revision_id"]):
        raise GuiError("component_preview", "The target/source or library changed. Preview the selection again.", 409)
    service.native_sources_match(plan["validation"].get("source_identity", {}))
    target.update(files=plan["files"], assets=plan["assets"], validation=None)
    if plan.get("schedule_binding") is not None:
        target["schedule_binding"] = plan["schedule_binding"]
    origins = dict(target.get("component_origins", {}))
    for component in plan["components"]:
        origins[component] = {k: plan[k] for k in ("donor_id", "donor_revision", "donor_revision_id", "seed_policy", "wind_indices")}
        origins[component]["previous_target_revision_id"] = plan["target_revision_id"]
    target["component_origins"] = origins
    if "plants" in plan["components"] and target.get("plant_generation"):
        target["previous_plant_generation"] = target.pop("plant_generation")
    service.reconcile_calibration(target)
    return service.store.save(target, plan["base_revision"])
