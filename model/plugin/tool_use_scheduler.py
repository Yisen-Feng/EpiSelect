"""
MultiTurn schedulers for TACoS workflows.
"""
import json
import re
import asyncio
from copy import deepcopy
from typing import Dict, Any, Optional

from types import SimpleNamespace
from typing import List, Dict, Any
from typing import Any as _AnyTypeAlias  # avoid optional external imports
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from my_utils import dict_from_hashable_json,dict_to_hashable_json,get_tags
from importlib.metadata import version
from packaging.version import Version

swift_ver = Version(version("ms-swift"))

if swift_ver >= Version("4.0"):
    from swift.rollout.multi_turn import MultiTurnScheduler, multi_turns,RolloutScheduler
    from swift.infer_engine.protocol  import RolloutOutput
else:
    from swift.plugin.multi_turn import MultiTurnScheduler, multi_turns,RolloutScheduler
    from swift.llm.infer.protocol import RolloutOutput
from dataset.prompt import PROMPT_DICT, SYS_PROMPT_DICT

class TacosNarrationWorkflowScheduler(MultiTurnScheduler):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.narration_prompt_key='narration'
        self.process_narration=lambda x: x
        self.use_narration_memory = True

    def build_narration_prompt(self, dataset_name, history, query):
        return PROMPT_DICT[dataset_name][self.narration_prompt_key].format(history, query)

    async def run(self, infer_request, request_config, **kwargs) -> List[RolloutOutput]:
        """
        infer_request:
            - videos: 多个选项的视频
            - messages: 第二轮的messages模板，只缺第一轮生成的narration
        """
        def chunk_segments(start: float, end: float, chunk: float = 20.0, min_last: float = 5.0):
            segs = []
            s = float(start)
            e = float(end)
            while s + chunk < e:
                segs.append([round(s, 2), round(s + chunk, 2)])
                s += chunk
            if e - s < min_last and segs:
                segs[-1][1] = round(e, 2)
            else:
                segs.append([round(s, 2), round(e, 2)])
            return segs

        def build_video_chunk(base_video: Dict[str, Any], st: float, ed: float):
            v = deepcopy(base_video)
            v['video_start'] = st
            v['video_end'] = ed
            v["total_pixels"]=64*v['min_pixels']#min_pixels默认16*32*32
            v["max_frames"]=2*64
            return v

        if hasattr(infer_request,"data_dict"):
            data_dict = infer_request.data_dict
        else:
            data_dict =  infer_request.objects["data_dict"][0]

        query = data_dict.get('query')


        async def process_option(opt_idx: int, base_video_obj: str, current_turn: int):
            base_video_obj=dict_from_hashable_json(base_video_obj)
            start = float(base_video_obj.get('video_start'))
            end = float(base_video_obj.get('video_end'))
            chunks = chunk_segments(start, end)
            descriptions = []
            outputs: List[RolloutOutput] = []
            dataset_name=data_dict['dataset_name']
            for ci, (cs, ce) in enumerate(chunks):
                messages = [
                    {"role": "system","content":SYS_PROMPT_DICT[dataset_name]['narration']},
                    {"role": "user", "content": self.build_narration_prompt(
                        dataset_name,
                        ''.join(descriptions) if self.use_narration_memory else '',
                        query,
                    )},
                ]
                req = deepcopy(infer_request)
                req.messages = messages
                req.videos = [dict_to_hashable_json(build_video_chunk(base_video_obj, cs, ce))]
                resp = await self.infer_engine.infer_async(req, request_config, **kwargs)
                choice = resp.choices[0]
                completion = choice.message.content
                outputs.append(RolloutOutput(
                    response=resp,
                    messages=messages + [{"role": "assistant", "content": completion}],
                    response_token_ids=getattr(choice, "token_ids", []) or [],
                    rollout_infos={
                        'stage': 'narration',
                        'option_idx': opt_idx,
                        'chunk_idx': ci,
                        'videos': req.videos,
                        'num_turns': current_turn,
                        'prompt_id': data_dict.get('prompt_id','')+'_narration_option{}_chunk{}'.format(opt_idx,ci)
                    }
                ))
                current_turn += 1
                descriptions.append('\n[{}-{}]: {}'.format(cs, ce, self.process_narration(completion)))
            return outputs, ''.join(descriptions),current_turn


        option_turns = []
        narr_by_option: List[str] = []
        narration_outputs: List[RolloutOutput] = []
        current_turn=0
        for i, v in enumerate(infer_request.videos):
            outputs, prev_narr,current_turn = await process_option(i, v, current_turn)
            narration_outputs.extend(outputs)
            narr_by_option.append(prev_narr)
            option_turns.append(current_turn-1)
            
        select_req = deepcopy(infer_request)
        select_req.messages[1]['content']=select_req.messages[1]['content'].format(*narr_by_option)
        assert select_req.messages[1]['content'].count('<video>') == len(select_req.videos)

        select_resp = await self.infer_engine.infer_async(select_req, request_config, **kwargs)
        select_choice = select_resp.choices[0]
        final_output = RolloutOutput(
            response=select_resp,
            messages=select_req.messages + [{"role": "assistant", "content": select_choice.message.content}],
            response_token_ids=select_choice.token_ids if select_choice.token_ids else [],
            rollout_infos={
                'stage': 'selection', 
                'videos': select_req.videos,
                'num_turns': current_turn,
                'option_turns': option_turns,
                'prompt_id': data_dict.get('prompt_id','')+'_selection'
            }
        )
        outputs=narration_outputs + [final_output]
        if 'request_id' in data_dict:
            #用于区分最后一轮和前面的轮次
            for idx,output in enumerate(outputs):
                if idx==len(outputs)-1:
                    output.rollout_infos['request_id']=data_dict.get('request_id')+'_selection'+f'_{idx}'
                else:
                    output.rollout_infos['request_id']=data_dict.get('request_id')+f'_{idx}'
        return outputs

class TacosNarrationConfidenceWorkflowScheduler(TacosNarrationWorkflowScheduler):
    def __init__(self,**kwargs):
        super().__init__(**kwargs)
        self.narration_prompt_key='narration_confidence'
        self.process_narration=lambda x: get_tags(x,['description'])[0]

multi_turns['tacos_narration_confidence_workflow'] = TacosNarrationConfidenceWorkflowScheduler
