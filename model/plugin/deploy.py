"""Run candidate selection against a local ms-swift inference server.

Run from the release root with ``python -m model.plugin.deploy --help``.
Video locations are set with TACoS_VIDEO_DIR and NLQ_VIDEO_DIR.
"""
import argparse
import asyncio
import os
import re
import time
from typing import Any, Dict
from importlib.metadata import version
from packaging.version import Version

if Version(version('ms-swift')) >= Version('4.0'):
    from swift.dataset import load_dataset
    from swift.infer_engine import InferClient, InferRequest, RequestConfig
else:
    from swift.llm import load_dataset, InferClient, InferRequest, RequestConfig

from my_utils import save_jsonl, make_json_safe, load_jsonl
from model.plugin.tool_use_scheduler import multi_turns
import dataset.time_select

def result_sample_id(result, id_field, dataset_name):
    return result[id_field]

async def run_single_infer(sample: Dict[str, Any], scheduler,client,model=None) -> Dict[str, Any]:
    
    
    if 'videos' in sample:
        infer_request = InferRequest(messages=sample['messages'], objects={"data_dict": [sample]}, videos=sample['videos'])
    else:
        infer_request = InferRequest(messages=sample['messages'], objects={"data_dict": [sample]})
    if scheduler is not None:
        request_config = RequestConfig(max_tokens=2048, temperature=0.7, repetition_penalty=1.0)
        rollouts = await scheduler.run(
            infer_request, request_config,model=model
        )
        if type(rollouts) is list:
            final_messages = rollouts[-1].messages
            completions=[final_messages]
        else:
            final_messages = rollouts.messages
            completions=[final_messages]
    else:
        request_config = RequestConfig(max_tokens=2048, temperature=0.7,n=8)
        resp_list = await asyncio.to_thread(client.infer, [infer_request], request_config)
        resp = resp_list[0]
        completions=[]
        for choice in resp.choices:
            completions.append(sample['messages']+ [{"role": "assistant", "content": choice.message.content}])
    results=[]
    for final_messages in completions:
        final_assistant = None
        for m in reversed(final_messages):
            if m['role'] == 'assistant' and m.get('content'):
                final_assistant = m
                break
        if final_assistant is None:
            print(final_messages)
            raise ValueError("No assistant message with content found in final messages.")
        result = {
            'qid': sample.get('qid'),
            'question_id': sample.get('question_id'),
            'timestamps': sample.get('timestamps'),
            'options': sample.get('options'),
            'response': final_assistant['content'] if final_assistant else '',
            'messages': final_messages,
            'info': sample.get('info', {})
        }
        results.append(result)
    return results

def is_valid(result: Dict[str, Any], dataset_name: str) -> bool:
    response=result['response']
    assert isinstance(response, str)
    response = response.strip()
    if not response:
        return False

    content_match = re.search(r'<confidence>(.*?)</confidence>', response)
    if content_match:
        confidence = int(content_match.group(1).strip())
    else:
        confidence=5
    if '<thinking>' in response:
        return True
    else:
        return '</think>' in response

async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model_name', type=str, default='default')
    parser.add_argument('--dataset', type=str, required=True)  # dataset直接传入
    parser.add_argument('--video_dir', type=str, default=os.environ.get('TIMESELECT_VIDEO_DIR'))
    parser.add_argument('--output_dir', type=str, default=None)
    parser.add_argument('--base_url', type=str, default='http://0.0.0.0:8010/v1')
    parser.add_argument('--api_key', type=str, default='EMPTY')
    parser.add_argument('--workers', type=int, default=1, help='Number of worker threads for concurrent inference (1 == single-threaded)')
    parser.add_argument('--scheduler', type=str, default='tacos_narration_confidence_workflow', help='Scheduler to use for multi-turn inference')
    parser.add_argument(
        "--data_range",
        nargs=2,          # 收两个值
        type=int,         # 都转成 int
        default=[0, 1],
        metavar=("idx", "total"),
    )
    args = parser.parse_args()

    dataset_name = args.dataset  # 使用传入的dataset
    print(f"Loading dataset {dataset_name}", flush=True)
    try:
        dataset = load_dataset([dataset_name], remove_unused_columns=False,load_from_cache_file=False)[0]
    except Exception as e:
        print(f"Failed to load dataset {dataset_name}. Ensure it's registered via dataset/time_select.py. Error: {e}", flush=True)
        raise
    model = args.model_name
    
    client = InferClient(base_url=args.base_url, api_key=args.api_key)
    if args.scheduler!="none":
        scheduler=multi_turns[args.scheduler](infer_engine=client)
    else:
        scheduler=None
    split_idx,split_num=args.data_range
    output_dir = args.output_dir or f'result/{model}/deploy_result'
    result_path = os.path.join(output_dir, f'{dataset_name}/{split_idx}/result.jsonl')
    os.makedirs(os.path.dirname(result_path), exist_ok=True)
    
    existing_results=[]
    result_dir = os.path.join(output_dir, dataset_name)
    existing_result_paths = []
    if os.path.isdir(result_dir):
        for shard_name in os.listdir(result_dir):
            if shard_name.isdigit():
                exist_result_path = os.path.join(result_dir, shard_name, "result.jsonl")
                if os.path.exists(exist_result_path):
                    existing_result_paths.append(exist_result_path)

    for exist_result_path in sorted(existing_result_paths):
        print(f"Found existing result file {exist_result_path}, loading existing results to skip completed samples.", flush=True)
        existing_results.extend(load_jsonl(exist_result_path))
    id_field="question_id" if "question_id" in dataset[0] else "qid"
    existing_qids = set()    
    for existing_result in existing_results:
        if is_valid(existing_result, dataset_name):
            existing_qids.add(result_sample_id(existing_result, id_field, dataset_name))
    processed = len(existing_qids)
    print(f"Found {len(existing_results)} existing results, {processed} valid results.", flush=True)
    
    
    dataset=dataset.shard(num_shards=split_num, index=split_idx, contiguous=True)
    
    results = []
    start = time.time()
    workers = max(1, int(args.workers))

    sem = asyncio.Semaphore(workers)
    async def _worker_run(sample_obj: Dict[str, Any]):
        async with sem:
            return await run_single_infer(sample_obj, scheduler,client,model=model)
    rest_data=[data for data in dataset if result_sample_id(data, id_field, dataset_name) not in existing_qids]
    total = len(rest_data)
    processed=0
    try_num=0
    while len(rest_data)>0 and try_num<=10:
        try_num+=1
        tasks = [asyncio.create_task(_worker_run(data)) for data in rest_data]
        
        for coro in asyncio.as_completed(tasks):
            out = await coro
            out = make_json_safe(out)
            if is_valid(out[0], dataset_name) or len(out)>1:
                existing_qids.add(result_sample_id(out[0], id_field, dataset_name))
            results.extend(out)
            processed += 1
            if processed % 10 == 0:
                print(f"Save intermediate results: {processed}/{total}. Took {time.time()-start:.1f}s", flush=True)
                save_jsonl(results, result_path)
                results = []
        rest_data=[data for data in dataset if result_sample_id(data, id_field, dataset_name) not in existing_qids]
        total=len(rest_data)
    save_jsonl(results, result_path)
    print(f"Saved {len(results)} results to {result_path}. Took {time.time()-start:.1f}s", flush=True)

if __name__ == '__main__':
    asyncio.run(main())
