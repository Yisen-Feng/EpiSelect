# Copyright (c) Alibaba, Inc. and its affiliates.
"""Main-method dataset registration; run commands from the release root."""
from typing import Any, Dict, Optional
from dataclasses import dataclass
import copy
import random
import os
import numpy as np
from importlib.metadata import version
from packaging.version import Version

if Version(version('ms-swift')) >= Version('4.0'):
    from swift.dataset import DatasetMeta, MessagesPreprocessor, register_dataset, RowPreprocessor
else:
    from swift.llm import DatasetMeta, MessagesPreprocessor, register_dataset, RowPreprocessor

from .prompt import PROMPT_DICT, SYS_PROMPT_DICT
from my_utils import compute_IoU, seconds_to_hms, dict_to_hashable_json, find_non_connected_indices

OPTIONS = 'ABCDEFGHIJKLMNOPQRSTUVWXYZ'
STRATEGY_REGISTRY = {'select_video_workflow_confidence': {
    'per_option_visual': True,
    'process_options': find_non_connected_indices,
    'is_options_time_hms': False,
    'prompt_orders': [{'user': ['prompt', 'question']}],
    'narration_format': 'format',
}}

@dataclass
class Config:
    excluded_video_ids: tuple = ('2a32863d-45ca-4b01-bb0c-137b4b11f93e', 'c85a2212-db93-4258-af1f-ba25d558d066')
    max_iou_overlap: float = 0.9
    min_diff_between_options: float = 0.5
    video_context: int = 1
    min_video_tokens: int = 16
    total_tokens: int = 2048
    Qwen2_5_pixel_divisor: int = 28 * 28
    Qwen3_pixel_divisor: int = 32 * 32
    supported_video_formats: tuple = ('mp4', 'mkv', 'webm', 'avi')

class TimeSelectPreprocessor(MessagesPreprocessor):

    def __init__(self,dataset_name,prompt_type,anno_type,model_name,video_dir_path,shuffle_seed,**kwargs):
        self.dataset_name=dataset_name
        self.sys_prompt = SYS_PROMPT_DICT[dataset_name][prompt_type]
        self.prompt = PROMPT_DICT[dataset_name][prompt_type]
        self.strategy=STRATEGY_REGISTRY[prompt_type]
        self.anno_type=anno_type
        self.video_dir_path=video_dir_path
        self.shuffle_seed=shuffle_seed
        self.shuffle_rng=random.Random(shuffle_seed)
        self.cfg=Config()
        self.prompt_orders=self.strategy['prompt_orders']
        if  model_name=="Qwen2_5":
            self.pixel_divisor=self.cfg.Qwen2_5_pixel_divisor
        elif model_name=="Qwen3":
            self.pixel_divisor=self.cfg.Qwen3_pixel_divisor
        super().__init__(**kwargs)

    def reset_shuffle_rng(self):
        self.shuffle_rng.seed(self.shuffle_seed)




    
    def filter_row(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        if row['video_id'] in self.cfg.excluded_video_ids:
            return None
        preds=copy.deepcopy(row['options'])  # [[start,end,score],...]
        preds=preds[:5]  # 最多5个选项
        iou_w_self = compute_IoU(preds, preds)
        new_preds = [preds[0]]
        for idx, (iou, pred) in enumerate(zip(iou_w_self, preds)):
            if idx == 0:
                continue
            if max(iou[:idx]) <= self.cfg.max_iou_overlap or self.anno_type != 'train':
                new_preds.append(pred)
        if len(new_preds) <= 1:
            return None
        preds = new_preds
        new_preds=[]
        for pred in preds:
            
            start=max(0, pred[0])
            end=min(row['duration'],pred[1])
            if end-start>0.1:
                new_preds.append([start,end])
        if len(new_preds)<=1:
            return None
        preds=new_preds


        pred_idxs, (video_start, video_end) = self.strategy['process_options'](preds)
        if len(pred_idxs) <= 1:
            return None
        new_preds = [preds[pred_idx] for pred_idx in pred_idxs]
        preds = new_preds 
        if video_start is not None:
            video_start = max(0, video_start - self.cfg.video_context)
            video_end = min(video_end + self.cfg.video_context, row["duration"])
            assert 0 <= video_start < video_end <= row['duration'] + 1e-6, \
            f"Bad span {video_start}-{video_end} for qid={row['query_id']}"
            row['video_start']=video_start
            row['video_end']=video_end

        if 'timestamps' in row:
            gt=row['timestamps']
            ious = compute_IoU(preds, gt)
            if self.anno_type == 'train':
                if ious.max() <  (ious.max(axis=1).min()+self.cfg.min_diff_between_options):
                    return None
                self.shuffle_rng.shuffle(preds)
        
            ious=compute_IoU(preds, gt)#[pred_num,gt_num(1)]
            row['ground_truth_ids']=np.argmax(ious.max(axis=1))
            row['ground_truth']=f"<answer> {OPTIONS[row['ground_truth_ids']]} </answer>"
        row['options']=preds
        return row

    def preprocess_row(self, row: Dict[str, Any]) -> Dict[str, Any]:
        row=self.filter_row(row)
        if row is None:
            return None
        vid = row['video_id']
        for ext in self.cfg.supported_video_formats:
            path = os.path.join(self.video_dir_path, f"{vid}.{ext}")
            if os.path.isfile(path):
                row['video'] = path
                break
        assert 'video' in row, f'Missing video: {vid} in {self.video_dir_path}'
        return row
    
    def get_question(self,row):
        per_option_visual=  self.strategy["per_option_visual"]
        
        is_options_time_hms=self.strategy.get("is_options_time_hms",False)
        narration_format=self.strategy.get("narration_format","None")
        if self.dataset_name == 'NLQ':
            query_prefix="QUESTION: "
        else:
            query_prefix="NARRATION: "
        question=query_prefix+row["query"]+'\n'
        video_list=[]
        option_str="OPTIONS: "
        for pred_idx,pred in enumerate(row['options']):
            if is_options_time_hms:
                option_str+='"{}. {} - {} ", '.format(OPTIONS[pred_idx],seconds_to_hms(pred[0]), seconds_to_hms(pred[1]))
            else:
                option_str+='"{}. {} second to {} second", '.format(OPTIONS[pred_idx],round(pred[0],2), round(pred[1],2))
            if narration_format=="normal":
                option_str+=row['narration_each_option_select_video'][str(round(pred[0],2))]+'\n'
            elif narration_format=="chunked":
                option_str+=row['narration_chunked'][str(round(pred[0],2))]+'\n'
            elif narration_format=="format":
                option_str+="{}\n"
            if per_option_visual:
                option_str+="<video>\n"
            total_pixels=self.cfg.total_tokens*self.pixel_divisor
            total_pixels_per_option=int(total_pixels/len(row['options']))
            max_frames_per_option=int(2*total_pixels_per_option//self.cfg.min_video_tokens//self.pixel_divisor)
            video_list.append(dict_to_hashable_json({
                        "type": "video",
                        "video": row["video"],
                        "video_start": pred[0],
                        "video_end": pred[1],
                        'min_pixels':self.cfg.min_video_tokens*self.pixel_divisor,
                        "total_pixels":total_pixels_per_option,
                        "max_frames":max_frames_per_option
                        }))
        question+=option_str
        return question,video_list
    def preprocess(self, row: Dict[str, Any]) -> Optional[Dict[str, Any]]:

        row=copy.deepcopy(row)
        row=self.preprocess_row(row)
        if row is None:
            return None
        messages = [
            {"role": "system", "content": self.sys_prompt},#1. sys prompt
        ]
        
        question,video_list=self.get_question(row)
        generate_narration_prompt= """
            Localize a series of activity events(includes {}) in the video, output the start and end timestamp for each event, and describe each event with sentences. 
            Provide the result in json format for time depiction.
            """.format(row['query'])
        content_map={
            "prompt": self.prompt,
            "question": question,
            "generate_narration_prompt":generate_narration_prompt,
        }
        for prompt_order in self.prompt_orders:
            for role,content in prompt_order.items():
                new_message={"role": role, "content": ""}
                if role=="assistant":
                    new_message["loss"]=False
                messages.append(new_message)
                for content_item in content:
                    if content_item=="video":
                        messages[-1]["content"]+="<video>\n"
                        video_list.append(dict_to_hashable_json({
                            "type": "video",
                            "video": row["video"],
                            "video_start": row['video_start'],
                            "video_end": row['video_end'],
                            'min_pixels':self.cfg.min_video_tokens*self.pixel_divisor,
                            "total_pixels":self.cfg.total_tokens*self.pixel_divisor,
                            "max_frames":(2*self.cfg.total_tokens)//self.cfg.min_video_tokens
                        }))
                    else:
                        messages[-1]["content"]+=content_map[content_item]+'\n'
            
        if self.anno_type=='test':
            
            messages.append({"role": "assistant", "content": ""})
        else:
            messages.append({"role": "assistant", "content": row['ground_truth']})
        return_dict={
            "messages":messages,
            "videos": video_list,
            "qid":row["query_id"],
            "timestamps": row['timestamps'] if 'timestamps' in row else [[0.0,0.0]],
            "options":row['options'],
            'query':row['query'],
            "dataset_name": self.dataset_name
        }
        if self.anno_type!='test':
            return_dict['ground_truth_ids']=row['ground_truth_ids']
        return return_dict

DATASETS = {
    'TACoS': ('data/tacos', 'TACoS_VIDEO_DIR', ('train_grpo', 'test')),
    'NLQ_v1': ('data/NLQ_v1', 'NLQ_VIDEO_DIR', ('train_grpo', 'val')),
    'NLQ_v2': ('data/NLQ_v2', 'NLQ_VIDEO_DIR', ('train_grpo', 'val')),
}
for dataset_name, (data_dir, video_env, splits) in DATASETS.items():
    for split in splits:
        register_dataset(DatasetMeta(
            preprocess_func=TimeSelectPreprocessor(
                dataset_name='TACoS',  # Intentionally preserve the source prompt mapping.
                prompt_type='select_video_workflow_confidence',
                anno_type='train' if split == 'train_grpo' else 'test',
                model_name='Qwen3', video_dir_path=os.environ.get(video_env), shuffle_seed=42,
            ),
            dataset_path=os.path.join(data_dir, f'{split}.jsonl'),
            dataset_name=f'{dataset_name}-{split}-select_video_workflow_confidence',
        ))

def remove_useless_columns(dataset):
    return dataset

RowPreprocessor.remove_useless_columns = staticmethod(remove_useless_columns)
