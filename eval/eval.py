"""NLQ ordinary IoU evaluator.

``--result_dir`` points to a directory containing one or more ``result.jsonl``
files; the script recursively reads all such files. The default annotation file
is ``data/NLQ_v2/val.jsonl`` and can be overridden with ``--anno_path``.
Predictions are filtered by ``<confidence>`` with default threshold 5; missing
or low-confidence results fall back to ``anno["options"][0]``. Scores are
written to ``score.json`` under ``--result_dir``.
"""

import argparse
import json
import os

import numpy as np

from my_utils import compute_IoU, extract_select_answer, get_tags, load_jsonl


def find_result_jsonl_files(result_dir):
    result_files = []
    for root, _, files in os.walk(result_dir):
        if "result.jsonl" in files:
            result_files.append(os.path.join(root, "result.jsonl"))
    return sorted(result_files)


def load_result_rows(result_dir):
    result_files = find_result_jsonl_files(result_dir)
    assert result_files, result_dir

    rows = []
    for result_file in result_files:
        rows.extend(load_jsonl(result_file))
    return rows, result_files


def extract_confidence(response):
    confidence = get_tags(response, ['confidence'])[0]
    if confidence is not None:
        return int(confidence)
    return 0


def build_result_dict(vlm_outputs, fail_num, confidence_threshold):
    qid_cnt = {}
    vlm_output_dict = {}

    for data in vlm_outputs:
        response = data["response"]
        confidence = extract_confidence(response)
        qid = data["qid"]
        qid_cnt[qid] = qid_cnt.get(qid, 0) + 1
        if confidence >= confidence_threshold and qid_cnt[qid] <= fail_num:
            vlm_output_dict[qid] = data

    return vlm_output_dict


def summarize_scores(iou_data, pred_num, fail_num):
    scores = {"fail_num": fail_num}
    scores["mIoU"] = float(np.mean(iou_data) * 100)
    IoU_R1_list = []
    for threshold in [0.3, 0.5, 0.7]:
        cnt = len([itm for itm in iou_data if itm > threshold])
        score = cnt / len(iou_data) * 100.0
        scores[f"IoU R1@ {threshold}"] = score
        IoU_R1_list.append(score)
    scores["avg_IoU_R1"] = sum(IoU_R1_list) / len(IoU_R1_list)
    scores["pred_num"] = pred_num
    scores["total_annos"] = len(iou_data)
    return scores


def evaluate_for_fail_num(annos, vlm_outputs, fail_num, confidence_threshold):
    vlm_output_dict = build_result_dict(vlm_outputs, fail_num, confidence_threshold)
    iou_data = []
    pred_num = 0

    for anno in annos:
        qid = anno["query_id"]

        if qid in vlm_output_dict:
            vlm_output = vlm_output_dict[qid]
            options = vlm_output["options"]
            response = vlm_output["response"]
            option_idx = extract_select_answer(response)

            if option_idx < len(options):
                pred = options[option_idx]
                pred_num += 1
            else:
                pred = anno["options"][0]
        else:
            option_idx = 0
            pred = anno["options"][0]

        iou = compute_IoU(pred, anno["timestamps"])
        iou_data.append(iou[0])

    return summarize_scores(iou_data, pred_num, fail_num)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--result_dir", type=str, required=True, help="Directory containing per-GPU result.jsonl files")
    parser.add_argument("--anno_path", type=str, default="data/NLQ_v2/val.jsonl", help="Path to annotation JSONL")
    parser.add_argument("--confidence_threshold", type=int, default=5)
    parser.add_argument("--max_fail_num", type=int, default=9)
    args = parser.parse_args()

    annos = load_jsonl(args.anno_path)
    vlm_outputs, result_files = load_result_rows(args.result_dir)

    all_scores = []
    for fail_num in range(args.max_fail_num + 1):
        scores = evaluate_for_fail_num(
            annos=annos,
            vlm_outputs=vlm_outputs,
            fail_num=fail_num,
            confidence_threshold=args.confidence_threshold,
        )
        all_scores.append(scores)
        print(fail_num, scores, scores["pred_num"], scores["total_annos"])

    score_output = {
        "anno_path": args.anno_path,
        "result_dir": args.result_dir,
        "result_files": result_files,
        "confidence_threshold": args.confidence_threshold,
        "max_fail_num": args.max_fail_num,
        "scores": all_scores,
    }
    with open(os.path.join(args.result_dir, "score.json"), "w", encoding="utf-8") as f:
        json.dump(score_output, f, indent=2, ensure_ascii=False)


if __name__ == "__main__":
    main()
