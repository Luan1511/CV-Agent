"""Evaluate source bounding boxes against saved human annotations at IoU 0.5."""
import hashlib
import json
from datetime import datetime, timezone


def iou(a, b):
    def corners(box):
        x, y, w, h = (box[k] for k in ("x", "y", "w", "h"))
        return (x-w/2, y-h/2, x+w/2, y+h/2)
    l, t, r, d = corners(a)
    ll, tt, rr, dd = corners(b)
    inter = max(0, min(r,rr)-max(l,ll)) * max(0, min(d,dd)-max(t,tt))
    union = a["w"]*a["h"] + b["w"]*b["h"] - inter
    return inter/union if union > 0 else 0


def audit_inputs(groups):
    return [{"image_id":i["id"], "file":i["file"], "platform":g["platform"], "dataset":g["dataset"],
               "search_run":g["run"], "source_boxes":i["boxes"],
               "target_source_boxes":i.get("target_boxes", i["boxes"]), "reference_boxes":i["edited"]["boxes"]}
              for g in groups if g["status"] == "accepted" for i in g["images"]
              if i.get("included", True) and i["review"] == "verified" and i["edited"] and i["edited"].get("boxes")]


def audit_version(images):
    return hashlib.sha256(json.dumps(images, sort_keys=True).encode()).hexdigest()


def evaluate(rid, groups):
    images = audit_inputs(groups)
    if not images:
        return None
    pairs = predictions = references = 0
    for image in images:
        source, reference = image["target_source_boxes"], image["reference_boxes"]
        predictions += len(source)
        references += len(reference)
        scores = sorted(((iou(a,b), ai, bi) for ai,a in enumerate(source) for bi,b in enumerate(reference)
                         if a["label"].strip().casefold() == b["label"].strip().casefold()), reverse=True)
        used_a, used_b = set(), set()
        for score, a, b in scores:
            if score >= 0.5 and a not in used_a and b not in used_b:
                used_a.add(a)
                used_b.add(b)
        pairs += len(used_a)
    version = audit_version(images)
    return {"requirement_id":rid, "version":version, "created_at":datetime.now(timezone.utc).isoformat(),
            "method":"one_to_one_same_class_iou_0.5", "images":images, "matched":pairs,
            "source_count":predictions,"reference_count":references,
            "precision":pairs/predictions if predictions else None, "recall":pairs/references}

