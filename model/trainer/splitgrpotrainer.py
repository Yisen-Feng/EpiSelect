import os
import json
import shutil
from pathlib import Path
import numpy as np
from swift.trainers.trainer_factory import TrainerFactory
from importlib.metadata import version
from packaging.version import Version

swift_ver = Version(version("ms-swift"))

if swift_ver >= Version("4.0"):
    from swift.rlhf_trainers import GRPOTrainer
    from swift.rlhf_trainers.rollout_mixin import DataType
    from swift.rlhf_trainers.utils import get_even_process_data
    from swift.rlhf_trainers.utils import profiling_decorator as patch_profiling_decorator
    from swift.rlhf_trainers.utils import profiling_context as patch_profiling_context
    # from swift.template import Template
    from swift.utils import to_device
    # from swift.dataset import RowPreprocessor
    TrainerFactory.TRAINER_MAPPING['grpo'] = 'model.trainer.splitgrpotrainer.SplitGRPOTrainer'
    TrainerFactory.TRAINING_ARGS_MAPPING['grpo'] = 'swift.rlhf_trainers.arguments.GRPOConfig'
else:
    from swift.trainers import GRPOTrainer
    from swift.trainers.rlhf_trainer.rollout_mixin import DataType
    from swift.trainers.rlhf_trainer.utils import patch_profiling_decorator,get_even_process_data,patch_profiling_context
    from swift.llm import RowPreprocessor, Template, to_device
    TrainerFactory.TRAINER_MAPPING['grpo'] = 'model.trainer.splitgrpotrainer.SplitGRPOTrainer'
    TrainerFactory.TRAINING_ARGS_MAPPING['grpo'] = 'swift.trainers.GRPOConfig'
from typing import Dict, Union, Any, List,Optional
import torch,time,math
import torch.nn as nn
import torch.distributed as dist
from collections import defaultdict, deque
from copy import deepcopy
from trl.trainer.grpo_trainer import RepeatSampler, nanmax, nanmin, nanstd
from transformers.utils import (
    is_sagemaker_mp_enabled,
    is_accelerate_available,
    is_torch_hpu_available,
    is_torch_mlu_available,
    is_torch_mps_available,
    is_torch_musa_available,
    is_torch_neuroncore_available,
    is_torch_npu_available,
    is_torch_optimi_available,
    is_torch_xla_available,
    is_torch_xpu_available,
)

from transformers.training_args import OptimizerNames
from transformers import TrainerCallback
if is_accelerate_available():
    import accelerate
    from accelerate.utils import DistributedType, send_to_device
    from accelerate.utils import gather, gather_object
class _RunAuditCallback(TrainerCallback):
    def __init__(self, trainer):
        self.trainer = trainer

    def on_step_begin(self, args, state, control, **kwargs):
        self.started = time.perf_counter()

    def on_step_end(self, args, state, control, **kwargs):
        self.trainer._record_gpu_phase('optimizer_step', self.started)


class SplitGRPOTrainer(GRPOTrainer):
    # Optional run audit files are separate from Swift's selection-only metrics.
    # Enable with TRAJECTORY_LOG_DIR; do not serialize decoded video tensors.
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        if 'TRAJECTORY_LOG_DIR' in os.environ:
            self.add_callback(_RunAuditCallback(self))

    @staticmethod
    def _run_json_default(value):
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().tolist()
        if isinstance(value, (np.ndarray, np.generic)):
            return value.tolist()
        raise TypeError(f'Unsupported run log value: {type(value).__name__}')

    def _write_run_record(self, name, record):
        root = Path(os.environ['TRAJECTORY_LOG_DIR'])
        assert root.is_dir(), root
        record = {
            'time': time.time(),
            'global_step': self.state.global_step,
            'rank': self.accelerator.process_index,
            **record,
        }
        path = root / f'{name}.rank{self.accelerator.process_index}.jsonl'
        with path.open('a', encoding='utf-8') as stream:
            stream.write(json.dumps(record, ensure_ascii=False, allow_nan=False,
                                    default=self._run_json_default) + '\n')

    def _record_gpu_phase(self, phase, started):
        torch.cuda.synchronize(self.accelerator.device)
        self._write_run_record('resources', {
            'phase': phase,
            'seconds': time.perf_counter() - started,
            'allocated_peak_bytes': torch.cuda.max_memory_allocated(self.accelerator.device),
            'reserved_peak_bytes': torch.cuda.max_memory_reserved(self.accelerator.device),
            'disk_free_bytes': shutil.disk_usage(self.args.output_dir).free,
        })

    def _save_checkpoint(self, *args, **kwargs):
        audit = 'TRAJECTORY_LOG_DIR' in os.environ
        if audit:
            # A historical resumable checkpoint is about 109 GiB. Keep room for
            # its replacement and other users; never delete pre-existing runs.
            free = shutil.disk_usage(self.args.output_dir).free
            minimum = int(os.environ.get('CHECKPOINT_MIN_FREE_GIB', '300')) * 1024**3
            if free < minimum:
                raise OSError(f'Checkpoint disk guard: {free / 1024**3:.1f} GiB free; '
                              f'{minimum / 1024**3:.1f} GiB required.')
            started = time.perf_counter()
            self._write_run_record('resources', {'phase': 'checkpoint_start'})
        result = super()._save_checkpoint(*args, **kwargs)
        if audit:
            self._record_gpu_phase('checkpoint', started)
        return result

    def training_step(
        self,
        model: nn.Module,
        inputs: dict[str, Union[torch.Tensor, Any]],
        num_items_in_batch: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        """
        change from ms-swift 3.10.0 GRPOTrainer.training_step
        """
        audit = 'TRAJECTORY_LOG_DIR' in os.environ
        if audit:
            started = time.perf_counter()
        if self.args.async_generate:
            # Wait for the eval rollout to complete
            while not self.is_async_generate_eval_rollout_done():
                time.sleep(0.1)
        """
        change from transformers-4.57.0 Trainer.training_step for multi step backward to save memory
        """
        # Prepare buffers for context parallelism

        cp_context, inputs = self._prepare_context_parallel_inputs(model, inputs)

        # Context manager is no-op if CP isn't enabled
        with cp_context():
            model.train()
            if hasattr(self.optimizer, "train") and callable(self.optimizer.train):
                self.optimizer.train()

            inputs = self._prepare_inputs(inputs)
            if is_sagemaker_mp_enabled():
                from transformers.trainer_pt_utils import smp_forward_backward
                loss_mb = smp_forward_backward(model, inputs, self.args.gradient_accumulation_steps)
                return loss_mb.reduce_mean().detach().to(self.args.device)
            chunk_loss=[]
            for chunk_inputs in inputs:
                
                with self.compute_loss_context_manager():
                    loss = self.compute_loss(model, chunk_inputs, num_items_in_batch=num_items_in_batch)

                del chunk_inputs
                if (
                    self.args.torch_empty_cache_steps is not None
                    and self.state.global_step % self.args.torch_empty_cache_steps == 0
                ):
                    if is_torch_xpu_available():
                        torch.xpu.empty_cache()
                    elif is_torch_mlu_available():
                        torch.mlu.empty_cache()
                    elif is_torch_musa_available():
                        torch.musa.empty_cache()
                    elif is_torch_npu_available():
                        torch.npu.empty_cache()
                    elif is_torch_mps_available():
                        torch.mps.empty_cache()
                    else:
                        torch.cuda.empty_cache()

                kwargs = {}

                # For LOMO optimizers you need to explicitly use the learning rate
                if self.args.optim in [OptimizerNames.LOMO, OptimizerNames.ADALOMO]:
                    kwargs["learning_rate"] = self._get_learning_rate()

                if self.args.n_gpu > 1:
                    loss = loss.mean()  # mean() to average on multi-gpu parallel training

                if self.use_apex:
                    from apex import amp

                    with amp.scale_loss(loss, self.optimizer) as scaled_loss:
                        scaled_loss.backward()
                else:
                    # Finally we need to normalize the loss for reporting if GA loss bug is not fixed during compute loss
                    if (
                        not self.model_accepts_loss_kwargs or num_items_in_batch is None
                    ) and self.compute_loss_func is None:
                        # If the model does not accept loss kwargs, we need to normalize the loss by the number of gradient accumulation steps
                        loss = loss / self.current_gradient_accumulation_steps

                    # Turning off loss scaling w.r.t. gradient accumulation when DeepSpeed is enabled
                    # https://github.com/huggingface/transformers/pull/35808
                    if self.accelerator.distributed_type == DistributedType.DEEPSPEED:
                        kwargs["scale_wrt_gas"] = False

                    self.accelerator.backward(loss, **kwargs)
                chunk_loss.append(loss.detach())
        if audit:
            self._record_gpu_phase('training_step', started)
        return torch.stack(chunk_loss).mean().detach()
    def merge_key(self,inputs, rollout_outputs,key):
        """Merge prompt ids from inputs and rollout outputs"""
        
        for input, output in zip(inputs, rollout_outputs):
            rollout_infos=output.rollout_infos
            if key in rollout_infos:
                input[key] = rollout_infos[key]
        return inputs
        
    def _infer_single_or_multi_turn(self,
                                    inputs: DataType,
                                    request_config,
                                    is_global_inputs: bool = False) -> List[DataType]:
        """加了个merge prompt id的步骤"""
        inputs = self._set_inputs_system(inputs)
        rollout_outputs = self._rollout(inputs, request_config, is_global_inputs)

        if not self.multi_turn_scheduler or self.enable_server_multi_turn:
            inputs = self._postprocess_rollout_outputs(inputs, rollout_outputs)
            seperate_training=os.environ.get("SEPERATE_TRAINING")
            if seperate_training=='true':
                inputs=self.merge_key(inputs, rollout_outputs, 'prompt_id')
            elif seperate_training!='false':
                raise ValueError(f"seperate_training must be true or false, but got {seperate_training}")
            return inputs

        return self._colocate_multi_turn_infer(inputs, rollout_outputs, request_config)
    @patch_profiling_decorator
    def _prepare_inputs(self, generation_batch: Dict[str, Union[torch.Tensor,
                                                                Any]]) -> List[Dict[str, Union[torch.Tensor, Any]]]:
        """
        change from ms-swift 3.10.0 GRPOTrainer.split_by_mini_batches
        Split the inputs into **more** mini-batches for save memory.
        """

        mode = 'train' if self.model.training else 'eval'
        if mode == 'train':
            num_rollout_samples = self.args.steps_per_generation * self.template.sequence_parallel_size
            generate_every = num_rollout_samples * self.num_iterations
            if self._step % generate_every == 0 or self._buffered_inputs is None:
                generation_batch = self._generate_and_score_completions(generation_batch)#实际是self.split_num*num_rollout_samples个mini batch
                self._buffered_inputs = generation_batch  # < this is the change
            chunk_id=self._step % num_rollout_samples
            chunk_size= len(self._buffered_inputs)//num_rollout_samples
            reminder= len(self._buffered_inputs)%num_rollout_samples
            start_idx= chunk_id*chunk_size + min(chunk_id, reminder)
            end_idx= start_idx + chunk_size + (1 if chunk_id<reminder else 0)
            inputs = self._buffered_inputs[start_idx:end_idx]
            self._step += 1
        else:
            inputs = self._generate_and_score_completions(generation_batch)
        return inputs
    
    def sort_by_pair_group_then_resp_len(self,records: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """
        videos数组完全相同的放一起，然后按“response_token_ids"的长度排序各组
        """
        groups= {}

        for i, d in enumerate(records):
            videos_norm = tuple(d["videos"])  # list may not be hashable

            resp_len = len(d["response_token_ids"][0])

            key = videos_norm
            if key not in groups:
                groups[key] = {"first_idx": i, "resp_len": resp_len, "items": []}
            else:
                groups[key]["resp_len"] = max(groups[key]["resp_len"], resp_len)
            groups[key]["items"].append(d)

        # 按“组”的 response_token_ids 长度排序；长度相同按首次出现顺序稳定排序
        ordered_groups = sorted(groups.values(), key=lambda g: (g["resp_len"], g["first_idx"]))

        out: List[Dict[str, Any]] = []
        for g in ordered_groups:
            out.extend(g["items"])  # 组内保持原始顺序
        return out
    def split_by_mini_batches(self, inputs: DataType) -> List[DataType]:
        """
        change from ms-swift 3.10.0 GRPOTrainer.split_by_mini_batches
        Split the inputs into **more** mini-batches for save memory.
        这里必须返回原inputs引用，_prepare_batch_inputs后面部分会修改inputs内容
        如果换到显存更大的机器上:
            - 增大batch_size，此时多卡跑不止一个prompt，需要合并后再分配，避免不同卡的backward次数（spg数目）不同：需要修改_prepare_batch_inputs
            - 增大seq_length，增大视频长度，可以从现在的8192（20s）增加到16384（40s）。
        """
        # world_size = dist.get_world_size(group=None)
        # output = [None] * world_size

        # dist.all_gather_object(output, inputs)
        # inputs = [p for sublist in output for p in sublist]
        # inputs=self.sort_by_pair_group_then_resp_len(inputs)
        # spg: int = math.ceil(len(inputs)/3/world_size) if mode == 'train' else 1#分chunk数目
        # rank=self.accelerator.process_index
        # inputs_len=len(inputs)
        # per_gpu_len=inputs_len//world_size
        # reminder=inputs_len%world_size
        # start_idx=rank*per_gpu_len+min(rank, reminder)
        # end_idx= start_idx + per_gpu_len + (1 if rank<reminder else 0)
        # inputs=inputs[start_idx:end_idx]
        # inputs = to_device(inputs, device=self.accelerator.device)
        if self.template.sequence_parallel_size == 1:

            mode: str = 'train' if self.model.training else 'eval'
            spg: int = math.ceil(len(inputs)/self.args.per_device_train_batch_size) if mode == 'train' else 1#分chunk数目

            chunk_size: int = len(inputs) // spg
            remainder: int = len(inputs) % spg
            spg_chunks = []

            start_idx: int = 0
            for i in range(spg):
                current_chunk_size: int = chunk_size + (1 if i < remainder else 0)
                end_idx: int = start_idx + current_chunk_size
                spg_chunks.append(inputs[start_idx:end_idx])
                start_idx = end_idx

            return spg_chunks
        else:
            raise NotImplementedError("SplitGRPOTrainer.split_by_mini_batches only supports sequence_parallel_size == 1")
    def _compute_advantages(self, inputs: DataType, rewards_per_func: torch.Tensor) -> torch.Tensor:
        """
        修改了Step 6，使得可以正确log多步轨迹的最后一步。
        """

        def normalize_advantages(advantages: torch.Tensor, rewards_std: torch.Tensor) -> torch.Tensor:
            """Normalize advantages if configured; otherwise, return as-is."""
            if self.args.scale_rewards!='none':
                return advantages / (rewards_std + 1e-4)
            return advantages

        def log_rewards_metrics(rewards: torch.Tensor, rewards_per_func_for_metrics: torch.Tensor):
            """Log reward statistics for monitoring. Only log once per unique request_id."""
            # rewards: [prompt_batch_size, self.num_generations]
            # rewards_per_func_for_metrics: [prompt_batch_size*self.num_generations, self.num_reward_funcs]
            mode = 'train' if self.model.training else 'eval'
            group_rewards = rewards.view(-1, self.num_generations)
            rewards_mean = group_rewards.mean(-1).mean().item()
            rewards_std = group_rewards.std(-1).mean().item()
            is_std_zero = torch.isclose(group_rewards.std(dim=1), torch.zeros_like(group_rewards.std(dim=1)))

            self._metrics[mode]['reward'].append(rewards_mean)
            self._metrics[mode]['reward_std'].append(rewards_std)
            self._metrics[mode]['frac_reward_zero_std'].append(is_std_zero.float().mean().item())

            # Log per-reward-function statistics using deduplicated rewards_per_func
            for i, name in enumerate(self.reward_func_names):
                col = rewards_per_func_for_metrics[:, i]
                self._metrics[mode][f'rewards/{name}/mean'].append(torch.nanmean(col).item())
                self._metrics[mode][f'rewards/{name}/std'].append(nanstd(col).item())

        def log_rewards_all(rewards_per_func: torch.Tensor):
            """Log all rewards for debugging."""
            for i, name in enumerate(self.reward_func_names):
                self._logs['rewards'][name].extend(rewards_per_func[:, i].tolist())

        # Step 0. Aggregate final reward using reward weights
        device = self.accelerator.device
        rewards = (rewards_per_func * self.reward_weights.unsqueeze(0)).nansum(dim=1)

        # --------------------------------------------------
        # Case 1: Default grouped mode
        # --------------------------------------------------
        if not self.dynamic_num_samples:
            grouped_rewards = rewards.view(-1, self.num_generations)
            group_rewards_mean = grouped_rewards.mean(dim=1)
            group_rewards_std = grouped_rewards.std(dim=1)

            # Broadcast stats back to the original shape
            group_rewards_mean = group_rewards_mean.repeat_interleave(self.num_generations)
            group_rewards_std = group_rewards_std.repeat_interleave(self.num_generations)

            # Compute advantages relative to group mean
            advantages = rewards - group_rewards_mean
            advantages = normalize_advantages(advantages, group_rewards_std)

            # Log metrics once per group
            log_rewards_metrics(rewards=grouped_rewards, rewards_per_func_for_metrics=rewards_per_func)

            # Log all rewards
            log_rewards_all(rewards_per_func)

            return advantages

        # --------------------------------------------------
        # Case 2: Request-aware mode
        # --------------------------------------------------
        else:
            for input in inputs:
                rollout_infos = input['rollout_infos']
                if 'request_id' in rollout_infos:
                    input['request_id'] = rollout_infos['request_id']
            prompt_ids = gather_object([inp['prompt_id'] for inp in inputs])
            request_ids = gather_object([inp['request_id'] for inp in inputs])
            assert rewards.shape[0] == len(prompt_ids) == len(request_ids)
            device = self.accelerator.device

            # Step 1. Deduplicate request_ids
            unique_indices = self._get_last_indices(request_ids)
            unique_request_ids = [request_ids[i] for i in unique_indices.cpu()]
            unique_prompt_ids = [prompt_ids[i] for i in unique_indices.cpu()]

            # Step 2. Validate rewards consistency within the same request_id
            for rid in set(request_ids):
                idxs = [i for i, r in enumerate(request_ids) if r == rid]
                if not torch.allclose(rewards[idxs], rewards[idxs[0]].expand(len(idxs)), atol=1e-6):
                    raise ValueError(f'Inconsistent rewards detected for request_id={rid}.')

            # Step 3. Group rewards by prompt_id and compute prompt-level mean/std
            unique_rewards = rewards[unique_indices]
            prompt_to_indices = {}
            for idx, pid in enumerate(unique_prompt_ids):
                prompt_to_indices.setdefault(pid, []).append(idx)

            prompt_means = torch.zeros(len(unique_rewards), device=device)
            prompt_stds = torch.zeros(len(unique_rewards), device=device)
            for pid, idxs in prompt_to_indices.items():
                idx_tensor = torch.tensor(idxs, device=device)
                r_group = unique_rewards[idx_tensor]
                prompt_means[idx_tensor] = r_group.mean()
                prompt_stds[idx_tensor] = r_group.std()

            # Step 4. Compute advantages
            request_advantages = unique_rewards - prompt_means
            request_advantages = normalize_advantages(request_advantages, prompt_stds)

            # adjust weights: grpo_autodl.sh中，需要把CONFIDENCE设为FALSE，避免CONFIDENCE被用两次。
            # completions=gather_object([inp['messages'][-1]['content'] for inp in inputs])
            # assert len(unique_request_ids)==len(completions), "should not deduplicate request_ids"+str(unique_request_ids)+str(request_ids)+str(len(completions))
            # assert len(completions)==len(request_advantages), "should not deduplicate request_ids"
            # for r_idx,(rid, completion) in enumerate(zip(unique_request_ids, completions)):
            #     # last*2
            #     # if rid.split("_")[-2] == 'selection':
            #     #     request_advantages[r_idx] *= 2

            #     # confidence weight
            #     try:
            #         confidence=get_tags(completion,["confidence"])[0]
            #         request_advantages[r_idx] *= float(confidence)/5.0
            #     except:
            #         pass

            # Map advantages back to original order
            rid_to_idx = {rid: idx for idx, rid in enumerate(unique_request_ids)}
            indices_in_unique = torch.tensor([rid_to_idx[r] for r in request_ids], device=device)
            advantages = request_advantages[indices_in_unique]

            # Step 5. Log metrics for unique request_ids
            last_turn_unique_indices=[]
            for i, rid in enumerate(request_ids):
                if rid.split("_")[-2]=='selection':
                    last_turn_unique_indices.append(i)
            last_turn_unique_indices = torch.tensor(last_turn_unique_indices, dtype=torch.long, device=self.accelerator.device)
            log_rewards_metrics(rewards=rewards[last_turn_unique_indices], rewards_per_func_for_metrics=rewards_per_func[last_turn_unique_indices])

            # Step 6. Log all rewards
            log_rewards_all(rewards_per_func[last_turn_unique_indices])
            self._logs['advantages'].extend(advantages[last_turn_unique_indices].tolist())
            return advantages
    @patch_profiling_decorator
    def _generate_and_score_completions(self, inputs: DataType) -> DataType:
        '''
        把advantage的记录放到了_compute_advantages里.
        删除了self.resample_encode_failed_inputs的使用，因为会给inputs返回相同的引用，导致后面出错。
        '''
        # resample for encoding failed data when set truncation_strategy 'delete'
        # if self.template.truncation_strategy == 'raise':
        #     inputs = self.resample_encode_failed_inputs(inputs)#这里给inputs里的每项返回了相同的引用，导致后面出错
        inputs = self._generate_completions(inputs)
        total_rewards_per_func = self._score_completions(inputs)
        mode = 'train' if self.model.training else 'eval'

        if self.dynamic_sample and mode == 'train':
            # dynamic sampling for std=0 groups
            inputs, total_rewards_per_func = self._dynamic_sampling(inputs, total_rewards_per_func)  # noqa
        audit = 'TRAJECTORY_LOG_DIR' in os.environ
        if audit:
            trajectory_ids = [inp['request_id'] for inp in inputs]
        total_advantages = self._compute_advantages(inputs, total_rewards_per_func)

        local_advantages = get_even_process_data(self, total_advantages)
        assert len(local_advantages) == len(inputs)
        for i, advantage in enumerate(local_advantages):
            inputs[i]['advantages'] = advantage
        if audit:
            local_rewards = get_even_process_data(self, total_rewards_per_func)
            assert len(local_rewards) == len(inputs) == len(trajectory_ids)
            for inp, trajectory_id, rewards in zip(inputs, trajectory_ids, local_rewards):
                record = {key: inp[key] for key in (
                    'qid', 'query', 'options', 'timestamps', 'ground_truth_ids',
                    'messages', 'videos', 'request_id', 'prompt_id', 'rollout_infos',
                )}
                assert isinstance(record['messages'][-1]['content'], str)
                if (self.args.multi_turn_scheduler == 'tacos_narration_confidence_workflow_no_memory'
                        and record['rollout_infos']['stage'] == 'narration'):
                    from dataset.prompt import PROMPT_DICT
                    assert [m['role'] for m in record['messages']] == ['system', 'user', 'assistant']
                    assert len(record['videos']) == 1
                    expected_prompt = PROMPT_DICT['TACoS']['narration_confidence_no_memory'].format(query=inp['query'])
                    assert record['messages'][1]['content'] == expected_prompt, 'Narration input contains unexpected history'
                record.update(trajectory_id=trajectory_id, mode=mode,
                              rewards=rewards, reward_names=self.reward_func_names,
                              advantage=inp['advantages'])
                self._write_run_record('trajectories', record)
        batch_encoded_inputs = self._prepare_batch_inputs(inputs)
        self._attach_advantages(inputs, batch_encoded_inputs)
        if audit:
            tensor_bytes = defaultdict(int)
            for batch in batch_encoded_inputs:
                for key, value in batch.items():
                    if isinstance(value, torch.Tensor) and value.is_cuda:
                        tensor_bytes[key] += value.numel() * value.element_size()
            self._write_run_record('resources', {
                'phase': 'prepared_inputs', 'turn_count': len(inputs),
                'chunk_sizes': [len(batch) for batch in self.split_by_mini_batches(inputs)],
                'cuda_tensor_payload_bytes_by_key': dict(tensor_bytes),
                'cuda_allocated_bytes': torch.cuda.memory_allocated(self.accelerator.device),
            })
        valid_inputs = []
        for inp in inputs:
            request_id = inp.get('request_id', 'unknown')
            if request_id.split("_")[-2]=='selection':
                valid_inputs.append(inp)
            # completion = inp['messages'][-1]['content']
            # if isinstance(completion, str):
            #     completion_decoded = completion
            # else:
            #     if isinstance(completion, list):
            #         token_ids = completion
            #     elif isinstance(completion, dict):
            #         token_ids = completion['token_ids']
            #     completion_decoded = self.processing_class.decode(token_ids)
            # if "<answer>" in completion_decoded:
            #     valid_inputs.append(inp)
        inputs=valid_inputs
        with patch_profiling_context(self, 'log_metrics'):
            # --- logs (prompts + completions) ---
            # --- logs (prompts + completions) ---
            messages = [inp['messages'][:-1] for inp in inputs]
            completions = [deepcopy(inp['messages'][-1]['content']) for inp in inputs]
            for i, completion in enumerate(completions):
                if isinstance(completion, str):
                    raise ValueError(f'split_by_mini_batches未返回原inputs引用，导致后面出错')
                    continue
                if isinstance(completion, list):
                    token_ids = completion
                elif isinstance(completion, dict):
                    token_ids = completion['token_ids']
                completions[i] = self.processing_class.decode(token_ids)
            # advantages= [inp['advantages'] for inp in inputs]

            valid_messages = self._gather_and_flatten(messages, flatten_level=0)
            valid_completions = self._gather_and_flatten(completions, flatten_level=0)

            
            # valid_rewards_cpu=[]
            # for valid_reward in valid_rewards:
            #     valid_rewards_cpu.append(valid_reward.cpu())
            # valid_rewards=torch.stack(valid_rewards_cpu,dim=0)
            self._logs['prompt'].extend(self._apply_chat_template_to_messages_list(valid_messages))
            self._logs['completion'].extend(valid_completions)
            # log metrics in inputs
            

            # Example: if you want to log extra data in the wandb / swanlab table,
            #          add them to metrics_to_gather
            # NOTE: every key you register must appear in ALL rollout outputs
            #       to avoid potential communication / synchronization issues
            metrics_for_logs_to_gather = {}

            if all('solution' in inp for inp in inputs):
                metrics_for_logs_to_gather['solution'] = [inp['solution'] for inp in inputs]

            if all('rollout_infos' in inp and 'num_turns' in inp['rollout_infos'] for inp in inputs):
                metrics_for_logs_to_gather['num_turns'] = [inp['rollout_infos']['num_turns'] for inp in inputs]

            if metrics_for_logs_to_gather:
                for key, value in metrics_for_logs_to_gather.items():
                    if key not in self._logs:
                        self._logs[key] = deque(maxlen=self.args.generation_batch_size)
                    self._logs[key].extend(self._gather_and_flatten(value, flatten_level=0))

        return batch_encoded_inputs

    def _attach_advantages(self, inputs, batch_encoded_inputs):
        # Current Swift attaches advantages after encoding; older versions did
        # this inside _prepare_batch_inputs. Preserve the existing per-turn values.
        batches = self.split_by_mini_batches(inputs)
        assert len(batches) == len(batch_encoded_inputs)
        for batch, encoded in zip(batches, batch_encoded_inputs):
            advantages = torch.stack([data['advantages'] for data in batch])
            if self.template.padding_free:
                advantages = torch.repeat_interleave(advantages, encoded['seq_lengths'])
            if 'advantages' in encoded:
                assert torch.equal(encoded['advantages'], advantages)
            encoded['advantages'] = advantages

    def get_chunked_inputs(self, inputs, start_idx, end_idx):
        '''
        ms-swift issue:6035修复
        '''
        chunk_inputs = {}
        # for LLM, slice the inputs
        for key, val in inputs.items():
            if isinstance(val, torch.Tensor):
                chunk_inputs[key] = val[start_idx:end_idx]
            else:
                chunk_inputs[key] = val
        if self.is_multimodal:
            # for MLLM, re-encode to get mm-related inputs
            origin_data = inputs['_origin_data'][start_idx:end_idx]
            template = self.template
            with self._template_context(template):
                encoded_data = [template.encode(data) for data in origin_data]
                # Visual tensors are rebuilt for this slice. A text-only
                # selection must not inherit video fields from the mixed batch.
                for key in ('pixel_values', 'pixel_values_videos', 'image_grid_thw', 'video_grid_thw'):
                    if key in chunk_inputs:
                        del chunk_inputs[key]
                chunk_inputs.update(to_device(template.data_collator(encoded_data, padding_to=chunk_inputs["logits_to_keep"] + 1), self.model.device))
                chunk_inputs.pop('labels', None)
        return chunk_inputs
# TrainerFactory.TRAINER_MAPPING['split_grpo'] = 'model.trainer.splitgrpotrainer.SplitGRPOTrainer'
# TrainerFactory.TRAINING_ARGS_MAPPING['split_grpo'] = 'swift.trainers.GRPOConfig'

# GRPOTrainer=SplitGRPOTrainer
