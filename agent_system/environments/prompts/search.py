# Copyright 2025 Nanyang Technological University (NTU), Singapore
# and the verl-agent (GiGPO) team.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# SEARCH_TEMPLATE_NO_HIS = """
# You are an expert agent tasked with answering the given question step-by-step.
# Your question: {task_description}

# Now it's your turn to respond for the current step.
# You should first conduct reasoning process. This process MUST be enclosed within <think> </think> tags. 
# After completing your reasoning, choose only one of the following actions (do not perform both):
# (1) If you find you lack some knowledge, you can call a search engine to get more external information using format: <search> your query </search>.
# (2) If you have enough knowledge to answer the question confidently, provide your final answer within <answer> </answer> tags, without detailed illustrations. For example, <answer>Beijing</answer>.
# """

# SEARCH_TEMPLATE = """
# You are an expert agent tasked with answering the given question step-by-step.
# Your question: {task_description}

# Prior to this step, you have already taken {step_count} step(s). Below is the interaction history where <search> </search> wrapped your past search queries and <information> </information> wrapped the corresponding search results returned by the external search engine. History:
# {memory_context}

# Now it's your turn to respond for the current step.
# You should first conduct reasoning process. This process MUST be enclosed within <think> </think> tags. 
# After completing your reasoning, choose only one of the following actions (do not perform both):
# (1) If you find you lack some knowledge, you can call a search engine to get more external information using format: <search> your query </search>.
# (2) If you have enough knowledge to answer the question confidently, provide your final answer within <answer> </answer> tags, without detailed illustrations. For example, <answer>Beijing</answer>.
# """


SEARCH_TEMPLATE_NO_HIS = "Answer the given question step by step. Start by reasoning inside <think>Your thought</think>. Evert time you get new information, you should reason again using <think>Your thought</think>. If you lack knowledge, search using <search>Your query</search> and it will return the top searched results in <information>Your information</information>. You can search multiple times as needed and each search should only search for one information about only one entity. For questions concerning more than one entities, break them down into steps and search for each piece of information. Finally, if you find no further external knowledge needed, you can directly provide the answer in <answer>Your answer</answer> without detailed explanations. For example, <answer>Beijing</answer>. Let's search step by step.\nQuestion: {task_description}"

SEARCH_TEMPLATE = """
Answer the given question step by step. Start by reasoning inside <think>Your thought</think>. Evert time you get new information, you should reason again using <think>Your thought</think>. If you lack knowledge, search using <search>Your query</search> and it will return the top searched results in <information>Your information</information>. You can search multiple times as needed and each search should only search for one information about only one entity. For questions concerning more than one entities, break them down into steps and search for each piece of information. Finally, if you find no further external knowledge needed, you can directly provide the answer in <answer>Your answer</answer> without detailed explanations. For example, <answer>Beijing</answer>. Let's search step by step.\nQuestion: {task_description}

Below is the interaction history:
{memory_context}
"""

SEARCH_TEMPLATE_NO_HIS_IMAGINARY = (
    "Answer the given question step by step. Start by drawing a plan inside <imaginary>Your imagination, which predicts the subsequent "
    "steps and plans you will take</imaginary>. Then, you should summarize your plans with words/phrases inside <keyword> and </keyword>,"
    " and evaluate your plans inside <analysis>Your analysis on your plans</analysis> and <confidence>Your confidence</confidence>. "
    "Following the above imagination and plan, you can reason inside <think>Your thought</think>. Evert time you get new information, "
    "you should plan and reason again. If you lack knowledge, search using <search>Your query</search> and it will "
    "return the top searched results in <information>Your information</information>. You can search multiple times "
    "as needed and each search should only search for one information about only one entity. For questions concerning "
    "more than one entities, break them down into steps and search for each piece of information. Finally, if you "
    "find no further external knowledge needed, you can directly provide the answer in <answer>Your answer</answer> "
    "without detailed explanations. For example, <answer>Beijing</answer>. Let's search step by step.\nQuestion: {task_description}"
)

SEARCH_TEMPLATE_IMAGINARY = (
    "Answer the given question step by step. Start by drawing a plan inside <imaginary>Your imagination, which predicts the subsequent "
    "steps and plans you will take</imaginary>. Then, you should summarize your plans with words/phrases inside <keyword> and </keyword>,"
    " and evaluate your plans inside <analysis>Your analysis on your plans</analysis> and <confidence>Your confidence</confidence>. "
    "Following the above imagination and plan, you can reason inside <think>Your thought</think>. Evert time you get new information, "
    "you should plan and reason again. If you lack knowledge, search using <search>Your query</search> and it will "
    "return the top searched results in <information>Your information</information>. You can search multiple times "
    "as needed and each search should only search for one information about only one entity. For questions concerning "
    "more than one entities, break them down into steps and search for each piece of information. Finally, if you "
    "find no further external knowledge needed, you can directly provide the answer in <answer>Your answer</answer> "
    "without detailed explanations. For example, <answer>Beijing</answer>. Let's search step by step.\nQuestion: {task_description}\n\n"
    "Below is the interaction history:\n{memory_context}"
)


