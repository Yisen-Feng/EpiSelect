TACOS_SYS_PROMPT="""
You will play the role of an intelligent assistant to analyze surveillance videos to help locate key segments based on the given text descriptions.
"""

TACOS_SELECT_VIDEO_CONFIDENCE_PROMPT="""
Watch the video descriptions, your task is to select the best video description OPTION that matches the given description (NARRATION).
Before your final answer, you must explain your thought process within <thinking> tag.
Then present your chosen option within <answer> tag.
Finally, provide your confidence level(from 0 to 5) for the response within <confidence> tag.(e.g., "<thinking>...</thinking> <answer> B </answer> <confidence> 3 </confidence>").
You MUST choose one of the options, no other format is allowed.
In the <answer> tag, ONLY ouput the letter.
"""

TACOS_NARRATION_PROMPT="""
The provided segment is a portion of the complete video. 
Given partial historical descriptions(MEMORY) and the target text(NARRATION), you need to briefly describe the events in the current segment(may not contain the target text).
MEMORY: {}
NARRATION: {}
<video>
"""

TACOS_NARRATION_CONFIDENCE_PROMPT="""
The provided segment is a portion of the complete video. 
Given partial historical descriptions(MEMORY) and the target text(NARRATION), 
First, you need to briefly describe the events in the current segment(may not contain the target text) in the <description> tag.
Then,according to the MEMORY and the current segment, you need to determine whether the current video matches the query in the <relevance> tag and give your confidence level(0-5) in the <confidence> tag.
(e.g. <description>...</description> <relevance>True</relevance> <confidence>3</confidence>)
MEMORY: {}
NARRATION: {}
<video>
"""
