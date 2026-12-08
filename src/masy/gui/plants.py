"""Version-bound native LEAF population design. No growth or transport."""
from __future__ import annotations

import yaml

from .documents import GuiError, asset_name, canonical, mode_checked, parse, references
from .store import digest


def dispatch(service, case_id, action, data):
    case = service.store.get(case_id)
    if mode_checked(case["mode"])["plants"] == "none":
        raise GuiError("plants_mode", "Choose a plant-enabled mode before designing a population.")
    if action == "apply":
        return apply(service, case, data)
    if type(data.get("base_revision")) is not int or data["base_revision"] != case["revision"]:
        raise GuiError("revision_conflict", "Save/reload the current case before generating plants.", 409)
    selected = data.get("catalog_asset")
    if selected is not None:
        selected = asset_name(selected)
        if selected not in {a["name"] for a in case["assets"]}:
            raise GuiError("catalog_asset", "Select a saved case source asset, or use its existing native catalog.")
    service.check_refs(case)
    with service.store.stage(case) as path:
        result = service.native.call("plant_catalog" if action == "catalog" else "plant_generate", case_path=path,
                                     mode=case["mode"], names=["maple", "leaf"],
                                     payload={"catalog_asset": selected, "config": data.get("config")})
    if result.get("error"):
        raise GuiError("plant_generation", result["error"], 422)
    if action == "catalog":
        return result
    identity = digest(canonical({"library_scope": service.library_scope, "case_revision_id": case["revision_id"], "config": result["config"],
                                 "catalog": result["catalog"], "sources": result["source_identity"]}))
    prefix = f"source/generated/{identity}/"
    assets = []
    for name, text in result.pop("generated_text").items():
        raw = text.encode("utf-8")
        if len(raw) > service.limits["max_asset_bytes"]:
            raise GuiError("plant_asset_budget", "Generated plant source exceeds the configured asset allowance.", 413)
        assets.append({"name": prefix + name, "sha256": service.store.put_blob(raw), "bytes": len(raw)})
    receipt = {"id": identity, "case_id": case_id, "case_revision_id": case["revision_id"],
               "base_revision": case["revision"], "assets": assets, "result": result,
               "library_scope": service.library_scope}
    receipt["receipt_sha256"] = digest(canonical(receipt))
    service.store.record("plant_generation", receipt)
    return {"generation_id": identity, "base_revision": case["revision"], "report": result["report"],
            "preview": result["preview"], "config": result["config"], "source_identity": result["source_identity"],
            "anchors": result["anchors"], "note": "Generated preview only. Use plants explicitly to save the selected layout as a new revision."}


def apply(service, case, data):
    receipt = service.store.get_record("plant_generation", data.get("generation_id"))
    if digest(canonical({k: v for k, v in receipt.items() if k != "receipt_sha256"})) != receipt["receipt_sha256"]:
        raise GuiError("plant_receipt", "The generation receipt changed.", 409)
    if (receipt["case_id"] != case["id"] or receipt["case_revision_id"] != case["revision_id"]
            or receipt["library_scope"] != service.library_scope):
        raise GuiError("plant_stale", "The case or library changed. Generate from the current saved revision before using the layout.", 409)
    if data.get("replace_existing") is not True:
        raise GuiError("plant_replacement", "Explicitly choose to replace the current authored vegetation with this generated population.")
    service.native_sources_match(receipt["result"]["source_identity"])
    assets = {a["name"]: a for a in case["assets"]}
    for asset in receipt["assets"]:
        raw = (service.store.root / "blobs" / asset["sha256"]).read_bytes()
        if digest(raw) != asset["sha256"] or len(raw) != asset["bytes"]:
            raise GuiError("plant_asset_changed", "A generated source asset changed; previous case revision remains saved.", 409)
        assets[asset["name"]] = asset
    case["assets"] = list(assets.values())
    prefix = receipt["assets"][0]["name"].rsplit("/", 1)[0] + "/"
    doc = parse(case["files"]["case.yaml"])
    doc["vegetation"] = {"source": "objects", "leaf": {"species": {"path": prefix + "species.json"},
                         "plants": {"path": prefix + "plants.csv"}}}
    if "import" in doc:
        doc["import"].pop("vegetation", None)
        if not doc["import"]:
            doc.pop("import")
    case["files"]["case.yaml"] = "# Selected native LEAF population; original plants remain in prior revisions.\n" + yaml.safe_dump(doc, sort_keys=False, allow_unicode=True)
    leaf = parse(case["files"].get("leaf.yaml", "{}"))
    leaf.update(species_catalog=receipt["result"]["catalog"], population=receipt["result"]["config"])
    case["files"]["leaf.yaml"] = yaml.safe_dump(leaf, sort_keys=False, allow_unicode=True)
    # A new chosen layout replaces only our previous generated source trio.
    # Old revisions/blobs remain intact; unrelated uploads and any old source
    # still referenced by another document remain in the current case too.
    old_names = set()
    for key in ("plant_generation", "previous_plant_generation"):
        previous_id = case.get(key, {}).get("generation_id", "")
        if len(previous_id) == 64 and all(c in "0123456789abcdef" for c in previous_id):
            old_names.update(f"source/generated/{previous_id}/{n}" for n in ("plants.csv", "plants.metadata.json", "species.json"))
    if old_names:
        needed = {n for _, n in references({k: parse(v) for k, v in case["files"].items()})}
        needed.update(n[:-4] + ".metadata.json" for n in list(needed) if n.lower().endswith(".csv"))
        case["assets"] = [a for a in case["assets"] if a["name"] not in old_names or a["name"] in needed]
    origins = dict(case.get("component_origins", {}))
    if "plants" in origins:
        case["previous_component_origins"] = {**case.get("previous_component_origins", {}), "plants": origins.pop("plants")}
        case["component_origins"] = origins
    case["plant_generation"] = {"generation_id": receipt["id"], "receipt_sha256": receipt["receipt_sha256"],
                                "source_identity": receipt["result"]["source_identity"], "anchors": receipt["result"]["anchors"],
                                "scope": "Initial generated-source origin only. Later manual edits are not certified by this receipt; actual source assets and authored recipe remain authoritative."}
    case["validation"] = None
    service.reconcile_calibration(case)
    return service.store.save(case, receipt["base_revision"])
