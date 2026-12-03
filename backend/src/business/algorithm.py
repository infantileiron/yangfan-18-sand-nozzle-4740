from .density import legacy_extract
from .tracks import normalize
from .worklist import RETRY, assign_tracks, consolidation


def analyze(rows, parameter, labels=None, clusters=None, neighborhood=None):
    """Score one run from the shared neighbourhood graph.

    ``labels``/``clusters`` come from extracting this run's own xi on the
    shared reachability graph.  They are identical to a full standalone
    ``OPTICS`` fit on the same input, so grouping, noise and representatives
    do not depend on which run built the graph first.
    """
    runs, scaled, conditions, features = normalize(rows)
    if labels is None or clusters is None:
        labels, clusters = legacy_extract(scaled, parameter)
    output = assign_tracks(runs, scaled, labels, clusters)
    retries = sum(track["decision"] == RETRY for track in output)
    handoff = consolidation(output)
    result = {
        "summary": f"{len(output)} 条试带提取为 {len(clusters)} 个工况，{retries} 条异常复跑。",
        "rows": output,
        "conditions": conditions,
        "features": features,
        "handoff": handoff,
        "metrics": [
            {"label": "有效工况", "value": len(clusters)},
            {"label": "噪声复跑条数", "value": retries},
            {"label": "可归并喷嘴", "value": sum(item["action"] == "可按工况归并" for item in handoff["recommendations"])},
        ],
        "notes": ["工况编号对应本次试带，跨批请按标样及测试条件对照。", "噪声样本的标样距离仅用于复跑诊断。"],
    }
    if neighborhood is not None:
        result["neighborhood"] = neighborhood
    return result
