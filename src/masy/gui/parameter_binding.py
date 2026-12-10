"""Saved manual references versus effective authored inputs; no migration."""
from .documents import parse


def binding_status(case, record, *, production_default=None):
    block = parse(case["files"]["model.yaml"]).get("reduced_detachment", {})
    if not isinstance(block, dict):
        block = {}
    recorded = record.get("activation_policy", "impact_only")
    effective = block.get("activation_policy", production_default)
    scalars = ("coefficient_c", "impact_threshold_m_s")
    same_values = all(type(block.get(k)) in (int, float) and block[k] == record[k] for k in scalars)
    consistent = (same_values and block.get("parameter_source") == "manual" and effective == recorded
                  if effective is not None else None)
    reason = ("Saved manual set matches the effective authored parameters."
              if consistent else "Saved manual reference is stale or unverified. Reattach the set or author its activation policy explicitly; the original saved revision is preserved.")
    return {"case_id": case["id"], "revision_id": case["revision_id"],
            "parameter_set_id": record["id"], "consistent": consistent,
            "record_activation_policy": recorded, "effective_case_activation_policy": effective,
            "reason": reason}
