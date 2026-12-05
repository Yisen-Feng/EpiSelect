from .tacos import (
    TACOS_SYS_PROMPT, TACOS_SELECT_VIDEO_CONFIDENCE_PROMPT,
    TACOS_NARRATION_PROMPT, TACOS_NARRATION_CONFIDENCE_PROMPT,
)

# Preserve the source registry: TACoS and both NLQ datasets use this prompt family.
PROMPT_DICT = {'TACoS': {
    'select_video_workflow_confidence': TACOS_SELECT_VIDEO_CONFIDENCE_PROMPT,
    'narration': TACOS_NARRATION_PROMPT,
    'narration_confidence': TACOS_NARRATION_CONFIDENCE_PROMPT,
}}
SYS_PROMPT_DICT = {'TACoS': {
    'select_video_workflow_confidence': TACOS_SYS_PROMPT,
    'narration': TACOS_SYS_PROMPT,
}}
