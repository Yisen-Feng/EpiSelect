import torch
from swift.llm.template.register import register_template
from swift.llm.template.template.qwen import Qwen3VLTemplate,QwenTemplateMeta,Template
from swift.llm.template.utils import findall
from swift.llm.template.constant  import MLLMTemplateType
from my_utils import dict_from_hashable_json
from qwen_vl_utils import fetch_image, fetch_video
from collections import OrderedDict
import threading
_CACHE = OrderedDict()
_CACHE_BYTES = 0
_LOCK = threading.Lock()
_CACHE_MAX_BYTES=16*(1024**3)  # 16GB
def _tensor_nbytes(t: torch.Tensor) -> int:
    return t.numel() * t.element_size()
def cached_fetch_video(video_str, return_video_sample_fps=True, **kwargs):
    global _CACHE_BYTES
    with _LOCK:
        hit = _CACHE.get(video_str, None)
        if hit is not None:
            return hit
    video = dict_from_hashable_json(video_str)    
    video, video_kwargs = fetch_video(video, return_video_sample_fps=return_video_sample_fps, **kwargs)
    t_bytes = _tensor_nbytes(video[0]) 
    if t_bytes > _CACHE_MAX_BYTES:
        return video, video_kwargs
    with _LOCK:
        # 再检查一次，避免并发重复写
        if video_str in _CACHE:
            _CACHE.move_to_end(video_str)
            return _CACHE[video_str]
        _CACHE[video_str] = (video, video_kwargs)
        _CACHE_BYTES += t_bytes
        while _CACHE_BYTES > _CACHE_MAX_BYTES and len(_CACHE) > 1:
            _, (old_video, _) = _CACHE.popitem(last=False)
            _CACHE_BYTES -= _tensor_nbytes(old_video[0])
    return video, video_kwargs
class Qwen3VLV1Template(Qwen3VLTemplate):
    # 将输入视频从字符串改为字典，支持控制键
    def replace_tag(self, media_type, index,
                    inputs):
        
        assert media_type in {'image', 'video'}
        kwargs = {'image_patch_size': self.processor.image_processor.patch_size} if self.version == 'v3' else {}
        if media_type == 'image':
            inputs.images[index] = fetch_image({'image': inputs.images[index]}, **kwargs)
            if self.mode == 'lmdeploy':
                return ['<|vision_start|>', [-100], '<|vision_end|>']
            else:
                return ['<|vision_start|><|image_pad|><|vision_end|>']
        else:
            if self.version == 'v3':
                kwargs['return_video_metadata'] = True
            
            # video = dict_from_hashable_json(inputs.videos[index])
            # video, video_kwargs = fetch_video(video, return_video_sample_fps=True, **kwargs)
            video, video_kwargs = cached_fetch_video(inputs.videos[index], return_video_sample_fps=True, **kwargs)
            
            if self.version == 'v2_5':
                inputs.mm_processor_kwargs.setdefault('fps', []).append(video_kwargs)
                tokens = ['<|vision_start|><|video_pad|><|vision_end|>']
            elif self.version == 'v3':
                if self.mode == 'vllm':
                    tokens = ['<|vision_start|><|video_pad|><|vision_end|>']
                else:
                    video, video_metadata = video
                    inputs.mm_processor_kwargs.setdefault('video_metadata', []).append(video_metadata)
                    tokens = ['<|video_pad|>']
            if isinstance(video, torch.Tensor):
                video = video.to(torch.uint8)
            inputs.videos[index] = video
            return tokens
    def _encode(self, inputs):
        encoded = Template._encode(self, inputs)
        processor = self.processor
        input_ids = encoded['input_ids']
        labels = encoded['labels']
        loss_scale = encoded.get('loss_scale', None)
        for media_type in ['images', 'videos']:
            mm_data = getattr(inputs, media_type)
            if mm_data:
                if media_type == 'images':
                    media_token = self.image_token_id
                    media_inputs = processor.image_processor(images=mm_data, return_tensors='pt', do_resize=False)
                    media_grid_thw = media_inputs['image_grid_thw']
                else:
                    split_token = self._tokenize('\n')[0]
                    inputs.mm_processor_kwargs["do_sample_frames"]=False#希望不要引入新的问题
                    media_inputs = processor(
                        text=['\n'.join(['<|vision_start|><|video_pad|><|vision_end|>'] * len(mm_data))],
                        videos=mm_data,
                        return_tensors='pt',
                        do_resize=False,
                        **inputs.mm_processor_kwargs)
                    splited_tokens = self._split_list(media_inputs['input_ids'][0].tolist(), split_token)
                    media_grid_thw = media_inputs['video_grid_thw']
                    media_inputs.pop('input_ids', None)
                    media_inputs.pop('attention_mask', None)
                    media_token = self.video_token_id
                idx_list = findall(input_ids, media_token)
                merge_length = processor.image_processor.merge_size**2

                def _get_new_tokens(i):
                    if media_type == 'images':
                        token_len = (media_grid_thw[i].prod() // merge_length)
                        return [media_token] * token_len
                    else:
                        return splited_tokens[i]

                input_ids, labels, loss_scale = self._extend_tokens(input_ids, labels, loss_scale, idx_list,
                                                                    _get_new_tokens)
                encoded.update(media_inputs)

        encoded['input_ids'] = input_ids
        encoded['labels'] = labels
        encoded['loss_scale'] = loss_scale
        return encoded
register_template(QwenTemplateMeta("qwen3_vl_v1", template_cls=Qwen3VLV1Template, default_system=None))