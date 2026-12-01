"""Convert an API-format workflow into the UI (canvas) format so it can be opened in ComfyUI.

Two JSON formats exist:
  * API format  : {node_id: {class_type, inputs, _meta}}. Only what is needed to RUN.
                  This is what POST /prompt accepts and what comfy_client.py sends.
  * UI format   : nodes with positions/sizes, explicit links list, widget values in
                  order. This is what the canvas saves/loads (drag-and-drop the file).
There is no server endpoint to convert API -> UI, so we rebuild it using /object_info
(which tells us each node's input order, which inputs are widgets, and output types).

python scripts/api_to_ui.py workflows/surfaceviz_harmonise_api.json workflows/surfaceviz_harmonise_ui.json
(needs ComfyUI running so it can read /object_info)
"""
import json
import sys

import requests

WIDGET_TYPES = {"INT", "FLOAT", "STRING", "BOOLEAN", "COMBO"}


def is_widget(spec) -> bool:
    t = spec[0]
    return isinstance(t, list) or t in WIDGET_TYPES


def convert(api: dict, info: dict) -> dict:
    ids = {nid: i + 1 for i, nid in enumerate(api)}       # API ids -> int ids
    # layout: column = longest path from a source node
    depth = {}

    def d(nid):
        if nid not in depth:
            ups = [v[0] for v in api[nid]["inputs"].values() if isinstance(v, list)]
            depth[nid] = 1 + max((d(u) for u in ups), default=-1)
        return depth[nid]
    for nid in api:
        d(nid)

    links, nodes, link_id = [], [], 0
    out_links = {nid: {} for nid in api}
    rows = {}
    for nid, node in api.items():
        cls = node["class_type"]
        spec = info[cls]
        order = spec.get("input_order", {})
        all_inputs = {**spec["input"].get("required", {}), **spec["input"].get("optional", {})}
        names = order.get("required", []) + order.get("optional", [])
        inputs, widgets = [], []
        for name in names:
            val = node["inputs"].get(name)
            s = all_inputs[name]
            if isinstance(val, list) and len(val) == 2 and isinstance(val[0], str):
                link_id += 1
                src, slot = val
                typ = info[api[src]["class_type"]]["output"][slot]
                links.append([link_id, ids[src], slot, ids[nid], len(inputs), typ])
                out_links[src].setdefault(slot, []).append(link_id)
                entry = {"name": name, "type": typ, "link": link_id}
                if is_widget(s):
                    entry["widget"] = {"name": name}
                inputs.append(entry)
            elif is_widget(s):
                widgets.append(val)
                if name in ("seed", "noise_seed"):
                    widgets.append("fixed")          # the "control after generate" widget
            elif val is None and not is_widget(s):
                inputs.append({"name": name, "type": s[0], "link": None})
        if cls == "LoadImage":
            widgets.append("image")                  # the upload button widget
        col = depth[nid]
        row = rows.get(col, 0)
        rows[col] = row + 1
        nodes.append({
            "id": ids[nid], "type": cls, "title": node.get("_meta", {}).get("title", cls),
            "pos": [40 + col * 380, 80 + row * 340], "size": [340, 220],
            "flags": {}, "order": 0, "mode": 0, "inputs": inputs, "outputs": [],
            "properties": {"Node name for S&R": cls}, "widgets_values": widgets,
        })
    for n, (nid, node) in zip(nodes, api.items()):
        spec = info[node["class_type"]]
        names = spec.get("output_name", spec["output"])
        n["outputs"] = [{"name": names[k], "type": t, "links": out_links[nid].get(k, []),
                         "slot_index": k} for k, t in enumerate(spec["output"])]
    for i, nid in enumerate(sorted(api, key=lambda x: depth[x])):
        next(n for n in nodes if n["id"] == ids[nid])["order"] = i
    return {"last_node_id": len(nodes), "last_link_id": link_id, "nodes": nodes,
            "links": links, "groups": [], "config": {}, "extra": {}, "version": 0.4}


def main(src, dst, url="http://127.0.0.1:8188"):
    api = json.load(open(src))
    info = requests.get(f"{url}/object_info", timeout=30).json()
    ui = convert(api, info)
    json.dump(ui, open(dst, "w"), indent=1)
    print(f"wrote {dst}: {len(ui['nodes'])} nodes, {len(ui['links'])} links")


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
