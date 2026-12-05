from importlib.metadata import version
from packaging.version import Version

swift_ver = Version(version("ms-swift"))

if swift_ver >= Version("4.0"):
    from swift.rewards import ORM, orms
else:
    from swift.plugin import ORM, orms
from typing import List,Dict
import sys
sys.path.append(".")
from my_utils import compute_max_iou_with_gt,get_tags
import re,copy,math,os
OPTIONS='ABCDEFGHIJKLMNOPQRSTUVWXYZ'
class Formating(ORM):
    def __init__(self,pattern=r'^<thinking>.*?</thinking>\s*<answer>.*?</answer>(?![\s\S])') -> None:
        self.pattern=pattern
    def __call__(self, completions, **kwargs) -> List[float]:
        """Reward function that checks if the completion has a specific format."""
        # pattern = r'^<thinking>.*?</thinking>\s*<answer>.*?</answer>(?![\s\S])'
        matches = [re.match(self.pattern, content, re.DOTALL | re.MULTILINE) for content in completions]
        return [1.0 if match else 0.0 for match in matches]

class MultiTurnORM(ORM):
    '''
    Reward function that evaluates the IoU of the selected option in the last turn of a multi-turn interaction.
    Each step's reward is the same according to the final answer provided by the model.
    '''
    def __call__(self, completions,request_id, **kwargs) -> List[float]:
        trajectory_ids=request_id
        global_trajectorys=kwargs.get('trajectory_inputs')

        last_turn_completions=[]
        for local_tra_id in trajectory_ids:
            total_trajectory_inputs = global_trajectorys[local_tra_id]
            # For reward calculation, we use the entire trajectory of this sample.
            # Here, we specifically evaluate only the last turn.
            last_turn_messages = total_trajectory_inputs[-1]['messages']
            last_turn_completion = last_turn_messages[-1]['content']
            last_turn_completions.append(last_turn_completion)
            # Compute reward based on math accuracy for the final completion.
        rewards = self.base_orm.__call__(last_turn_completions,  **kwargs)
        return rewards

class MultiTurnConfidenceFormating(MultiTurnORM):
    def __init__(self, **kwargs) -> None:
        self.base_orm=Formating(r'^[\s\S]*?<thinking>.*?</thinking>\s*<answer>.*?</answer>\s*<confidence>.*?</confidence>(?![\s\S])')

def RelevanceConfidence(trajectory_input,ious) -> float:
    '''
    计算回答的相关性和置信度得分
    '''
    messages = trajectory_input['messages']
    completion = messages[-1]['content']
    option_idx=trajectory_input['rollout_infos']['option_idx']
    mid=ious[option_idx]

    relevance,confidence=get_tags(completion,["relevance","confidence"])
    relevance_dict={'True':True,'False':False}
    relevance_gt=ious[option_idx] > 0
    confidence_env=os.environ.get('CONFIDENCE')
    if confidence_env=='false':
        try:
            relevance=relevance_dict[relevance]
            if relevance==relevance_gt:
                return max(ious)
            else:
                return 0.0
        except Exception:
            return 0.0
    elif confidence_env!='true':
        raise ValueError(f"Unknown CONFIDENCE env: {confidence_env}")
    try:
        relevance=relevance_dict[relevance]
        confidence_level = int(confidence)
        confidence_level = max(0, min(5, confidence_level))  # Clamp between 0 and 5
        mid=max(0.1, min(0.9, mid))  # Clamp between 0.1 and 0.9
        if relevance==relevance_gt:
            return mid+((1-mid)*(confidence_level/5))
        else:
            return mid-((mid)*(confidence_level/5))
    except Exception:
        return 0.0

def SelectionRelevanceConfidence(trajectory_input,ious):
    messages = trajectory_input['messages']
    completion = messages[-1]['content']
    answer,confidence=get_tags(completion,["answer","confidence"])
    confidence_env=os.environ.get('CONFIDENCE')
    if confidence_env=='false':
        try:
            index=OPTIONS.index(answer)
            current_scores=[]
            for idx in range(len(ious)):
                trajectory_input={
                    'messages': [{
                        'content': f'''
                                <relevance>{str(index==idx)}</relevance>
                                    '''}],
                    'rollout_infos': {
                        'option_idx':idx,
                    },
                    'ground_truth_ids':trajectory_input['ground_truth_ids']
                }
                current_scores.append(RelevanceConfidence(trajectory_input,ious))
            current_score=sum(current_scores)/len(current_scores)
            return current_score
        except Exception:
            return 0.0
    elif confidence_env!='true':
        raise ValueError(f"Unknown CONFIDENCE env: {confidence_env}")
    try:
        index=OPTIONS.index(answer)
        current_scores=[]
        for idx in range(len(ious)):
            trajectory_input={
                'messages': [{
                    'content': f'''
                            <relevance>{str(index==idx)}</relevance>
                            <confidence>{confidence}</confidence>
                                '''}],
                'rollout_infos': {
                    'option_idx':idx,
                },
                'ground_truth_ids':trajectory_input['ground_truth_ids']
            }
            current_scores.append(RelevanceConfidence(trajectory_input,ious))
        current_score=sum(current_scores)/len(current_scores)

    except Exception:
        current_score=0.0
    return current_score

class MultiTurnRelevanceConfidenceORM(ORM):
    '''
    step-level级别的奖励
    step-level的奖励直接相减方差很大，应该使用PBRS方法进行平滑
    使用最终得分减去上一步得分作为奖励效果不好
    现在改为直接使用当前步的得分作为奖励
    '''
    def __call__(self, completions,options,timestamps,rollout_infos, **kwargs) -> List[float]:
        trajectory_ids: List[str] = kwargs.get('request_id')

        global_trajectorys: Dict[str, List[Dict]] = kwargs.get('trajectory_inputs')

        rewards=[]
        
        for completion,option,sol,rollout_info,local_tra_id in zip(completions,options,timestamps,rollout_infos, trajectory_ids):
            total_trajectory_inputs = global_trajectorys[local_tra_id]
            ious = compute_max_iou_with_gt(option,sol)
            curr_idx=rollout_info['num_turns']
            # 计算上一步和当前步的状态得分
            if 'chunk_idx' in rollout_info:
                if rollout_info['chunk_idx']==0:
                    previous_score=0.0
                else:
                    previous_trajectory_input=total_trajectory_inputs[curr_idx-1]
                    assert previous_trajectory_input['rollout_infos']['chunk_idx']==rollout_info['chunk_idx']-1
                    previous_score=RelevanceConfidence(previous_trajectory_input,ious)
                current_score=RelevanceConfidence(total_trajectory_inputs[curr_idx],ious)
            else:
                option_turns=rollout_info['option_turns']
                previous_scores=[]
                for option_turn in option_turns:
                    previous_scores.append(RelevanceConfidence(total_trajectory_inputs[option_turn],ious))
                previous_score=sum(previous_scores)/len(previous_scores)
                assert curr_idx==option_turns[-1]+1
                current_score=SelectionRelevanceConfidence(total_trajectory_inputs[curr_idx],ious)
            final_score=SelectionRelevanceConfidence(total_trajectory_inputs[-1],ious)
            # rewards.append(final_score-previous_score)
            # rewards.append(current_score)
            # rewards.append(final_score)#消融
            rewards.append(current_score+final_score-previous_score)
            # rewards.append(current_score+math.exp(final_score-previous_score-1))
            # rewards.append(current_score-previous_score)
        return rewards

class MultiTurnRelevanAndAnswerFormating(ORM):
    def __init__(self, **kwargs) -> None:
        self.narration_orm=Formating(r'^[\s\S]*?<description>.*?</description>\s*<relevance>.*?</relevance>\s*<confidence>.*?</confidence>(?![\s\S])')
        self.selection_orm=MultiTurnConfidenceFormating()
    def __call__(self, completions,request_id,rollout_infos, **kwargs) -> List[float]:
        rewards=[]
        for completion,rid,rollout_info in zip(completions,request_id, rollout_infos):
            if rollout_info['stage']=='narration':
                rewards.append(self.narration_orm.__call__([completion],  **kwargs)[0])
            else:
                assert rollout_info['stage']=='selection'
                rewards.append(self.selection_orm.__call__([completion],[rid],  **kwargs)[0])
        return rewards

orms['multi_turn_relevance_confidence'] = MultiTurnRelevanceConfidenceORM
orms['multi_turn_relevance_and_answer_formating'] = MultiTurnRelevanAndAnswerFormating
