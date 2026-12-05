import json,re
from typing import List, Tuple
from typing import Any

def _short_repr(x: Any, max_len: int = 80) -> str:
    s = repr(x)
    if len(s) > max_len:
        s = s[: max_len - 3] + "..."
    return s

def print_tree(obj: Any, *, max_depth: int = 50) -> None:
    """
    打印 dict/list 混合结构为“文件夹树”：
    - dict: 每个 key 递归解析
    - list/tuple: 只取第 1 个元素 (index 0) 递归解析，并标注长度
    - 其他: 作为叶子节点打印 type + repr
    """
    seen = set()  # 防止循环引用导致死递归

    def rec(node: Any, prefix: str, is_last: bool, name: str, depth: int):
        branch = "└── " if is_last else "├── "
        line_prefix = prefix + branch

        if depth > max_depth:
            print(line_prefix + f"{name}  <max_depth={max_depth} reached>")
            return

        # 循环引用保护：只对容器做检测
        nid = id(node)
        if isinstance(node, (dict, list, tuple)):
            if nid in seen:
                print(line_prefix + f"{name}  <cycle>")
                return
            seen.add(nid)

        # dict：遍历所有 key
        if isinstance(node, dict):
            print(line_prefix + f"{name}/  (dict, {len(node)} keys)")
            items = list(node.items())
            # 可选：按 key 排序更稳定；不保证所有 key 可比
            try:
                items.sort(key=lambda kv: str(kv[0]))
            except Exception:
                pass

            child_prefix = prefix + ("    " if is_last else "│   ")
            for i, (k, v) in enumerate(items):
                kname = str(k) if isinstance(k, str) else repr(k)
                rec(v, child_prefix, i == len(items) - 1, kname, depth + 1)
            return

        # list/tuple：只取第 1 项
        if isinstance(node, (list, tuple)):
            n = len(node)
            typ = "list" if isinstance(node, list) else "tuple"
            if n == 0:
                print(line_prefix + f"{name}/  ({typ}, 0 items)  <empty>")
                return
            print(line_prefix + f"{name}/  ({typ}, {n} items)  [show 0]")
            child_prefix = prefix + ("    " if is_last else "│   ")
            rec(node[0], child_prefix, True, "[0]", depth + 1)
            return

        # 叶子
        print(line_prefix + f"{name}: {type(node).__name__} = {_short_repr(node)}")

    # root 单独打印
    print("<root>")
    rec(obj, prefix="", is_last=True, name=".", depth=0)
def get_tags(content,tags):
    results=[]
    for tag in tags:
        content_match = re.search(r'<{tag}>(.*?)</{tag}>'.format(tag=tag), content, flags=re.DOTALL)
        student_answer = content_match.group(1).strip() if content_match else None
        results.append(student_answer)
    return results
def make_json_safe(obj):
    # 1. 原子类型：直接返回
    if isinstance(obj, (str, int, float, bool)) or obj is None:
        return obj

    # 2. 字典：递归处理 key / value
    if isinstance(obj, dict):
        return {str(k): make_json_safe(v) for k, v in obj.items()}

    # 3. 序列类型：递归处理元素
    if isinstance(obj, (list, tuple, set)):
        return [make_json_safe(v) for v in obj]

    # 4. Pydantic / OpenAI 这种模型：优先用 model_dump/dict
    if hasattr(obj, "model_dump"):
        return make_json_safe(obj.model_dump())
    if hasattr(obj, "dict"):
        return make_json_safe(obj.dict())

    # 5. 一般自定义类：用 __dict__ 再递归
    if hasattr(obj, "__dict__"):
        return make_json_safe(vars(obj))

    # 6. 实在搞不定的，退一步转成字符串
    return str(obj)

def dict_to_hashable_json(d: dict) -> str:
    # sort_keys 确保键顺序稳定，separators 去掉多余空白，ensure_ascii=False 便于中文
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)

def dict_from_hashable_json(s: str) -> dict:
    return json.loads(s)
def load_jsonl(filename):
    data = []
    with open(filename, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:      # 跳过空行
                continue
            data.append(json.loads(line))
    return data
def save_jsonl(data, filename):
    """data is a list"""
    with open(filename, "a") as f:
        f.write("\n".join([json.dumps(e) for e in data])+"\n")
def compute_IoU(pred, gt):
    """Compute the IoU given predicted and ground truth windows."""
    import numpy as np

    assert isinstance(pred, list) and isinstance(gt, list)
    pred_is_list = isinstance(pred[0], list)
    gt_is_list = isinstance(gt[0], list)
    if not pred_is_list:
        pred = [pred]
    if not gt_is_list:
        gt = [gt]
    pred, gt = np.array(pred), np.array(gt)
    inter_left = np.maximum(pred[:, 0, None], gt[None, :, 0])
    inter_right = np.minimum(pred[:, 1, None], gt[None, :, 1])
    inter = np.maximum(0.0, inter_right - inter_left)
    union_left = np.minimum(pred[:, 0, None], gt[None, :, 0])
    union_right = np.maximum(pred[:, 1, None], gt[None, :, 1])
    union = np.maximum(0.0, union_right - union_left)
    overlap = np.divide(inter, union, out=np.zeros_like(inter, dtype=np.float64), where=union > 0)
    # 可选：把可能存在的 NaN/Inf 再清理
    overlap = np.nan_to_num(overlap, nan=0.0, posinf=0.0, neginf=0.0)
    if not gt_is_list:
        overlap = overlap[:, 0]
    if not pred_is_list:
        overlap = overlap[0]
    return overlap

def compute_max_iou_with_gt(pred, gt):
    """Compute each prediction's best IoU against one or more GT windows."""
    import numpy as np

    assert isinstance(pred, list) and isinstance(gt, list)
    assert len(pred) > 0 and len(gt) > 0
    pred_is_list = isinstance(pred[0], list)
    gt_is_list = isinstance(gt[0], list)
    ious = compute_IoU(pred, gt)
    if pred_is_list:
        if gt_is_list:
            return ious.max(axis=1)
        return ious
    if gt_is_list:
        return float(np.max(ious))
    return float(ious)

def segment_key(segment) -> str:
    start = 0.0 if float(segment[0]) == 0 else float(segment[0])
    end = 0.0 if float(segment[1]) == 0 else float(segment[1])
    return f"{start:.2f},{end:.2f}"

def overlap_or_touch(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
        # 闭区间相交或相接
        return not (a[1] < b[0] or b[1] < a[0])
def connected_to_first(rows: List[List[float]]):
    """
    给定形如 [[start, end, score], ...] 的数组，
    返回与第一个区间相连的区间下标（0-based）, 以及这些区间的最小起点和最大终点。
    相连定义：区间相交或首尾相接（闭区间），即 a2 <= b1 且 b2 >= a1。(通过链式相连（传递闭包）也算)
    忽略每行第3个数。
    """
    if not rows:
        return []
    # 取前两个数作为区间
    intervals: List[Tuple[float, float]] = [(r[0], r[1]) for r in rows]
    target_start, target_end = intervals[0]

    


    # 传递式：不断扩张当前可达的覆盖区间
    visited = set([0])
    cur_start, cur_end = target_start, target_end
    changed = True
    while changed:
        changed = False
        for i, (s, e) in enumerate(intervals):
            if i in visited and not (s > cur_end or e < cur_start):
                # 已访问且本就落在覆盖里，跳过
                continue
            if overlap_or_touch((cur_start, cur_end), (s, e)):
                if i not in visited:
                    visited.add(i)
                    # 扩张覆盖区间
                    cur_start = min(cur_start, s)
                    cur_end = max(cur_end, e)
                    changed = True

    min_start = min(intervals[i][0] for i in visited)
    max_end   = max(intervals[i][1] for i in visited)
    return sorted(visited), (min_start, max_end)
from typing import List

def find_non_connected_indices(intervals: List[List[float]]) -> List[int]:
    """
    intervals: [[start, end, score], ...]
    返回: 彼此之间也不相连的区间下标（0-based）
    不改变原数组顺序，按原顺序贪心选择。
    """

    if not intervals:
        return []

    selected_indices: List[int] = []

    for idx in range(0, len(intervals)):
        cur = intervals[idx]

        #必须与已经选中的区间都不相连
        conflict = False
        for j in selected_indices:
            if compute_IoU(cur, intervals[j]) > 0:  # 只要有重叠就算冲突
                conflict = True
                break

        if not conflict:
            selected_indices.append(idx)

    return selected_indices,(None,None)

def seconds_to_hms(seconds: int) -> str:
    seconds=round(seconds)
    assert type(seconds) == int
    #TODO:支持小数
    h = seconds // 3600
    m = (seconds % 3600) // 60
    s = seconds % 60
    if h > 0:
        return f"{h:02}:{m:02}:{s:02}"
    else:
        return f"{m:02}:{s:02}"
def extract_select_answer(output_string):
    answer_content = get_tags(output_string, ['answer'])[0]
    options='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
    if answer_content is not None:
        if answer_content in options:
            return options.index(answer_content)
    return 0
