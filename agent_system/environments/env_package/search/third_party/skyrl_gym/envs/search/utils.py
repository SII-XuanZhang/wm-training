# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 Search-R1 Contributors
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
# Adapted from https://github.com/PeterGriffinJin/Search-R1/blob/main/verl/utils/reward_score/qa_em.py

import re
import string
import ast
import json

import asyncio
from openai import AsyncOpenAI, OpenAI


JUDGE_PROMPT = """You are an evaluation assistant. Please determine if the predicted answer is equivalent to the labeled answer.

Question: {question}

Labeled Answer: {gt_answer}

Predicted Answer: {pred_answer}

Did the model give an answer **equivalent** to the labeled answer? Please respond with "Correct" if they are equivalent, or "Incorrect" if they are not equivalent.

The output should in the following json format:
```json
{{
    "judgement": your judgement result, can only be "Correct" or "Incorrect",
}}
```
"""


def cal_metrics(raw_response):
    mbe = None
    for parse_fn in [json.loads, ast.literal_eval]:
        try:
            mbe = parse_fn(raw_response.split("```json")[-1].split("```")[0].strip())
            break
        except:
            print(f"[WARNING] Error parsing {[raw_response]}")

    if mbe is None and '"judgement": "incorrect"' in raw_response.lower():
        return False
    if mbe is None and ('"judgement": "correct"' in raw_response.lower() or '"judgement": correct' in raw_response.lower()):
        return True
    if mbe is None:
        return "Invalid"
    return "judgement" in mbe and mbe["judgement"].lower() == "correct" 

def extract_confidence(text):
    match = re.search(r'<confidence>(\d+)%</confidence>', text)
    if match:
        percent_value = int(match.group(1))
        return percent_value / 100
    return None

DEEPSEEK_BASE_URL = "Your URL"
DEEPSEEK_MODEL = "DeepSeek-V3.1"
DEEPSEEK_API_KEY = "Your API Key"

deepseek_client = OpenAI(
    base_url=DEEPSEEK_BASE_URL,
    api_key=DEEPSEEK_API_KEY,
    timeout=100,
    max_retries=1
)

sampling_params = {
    "max_tokens": 1024,
    "temperature": 0.6,
    "top_p": 0.95,
}


def LLM_judge_score(question, pred_answer, gt_answer):
    for i in range(1):
        try:
            messages = [
                {"role": "user", "content": JUDGE_PROMPT.format(question=question, pred_answer=pred_answer, gt_answer=gt_answer)},
            ]
            response = deepseek_client.chat.completions.create(
                model=DEEPSEEK_MODEL,
                messages=messages,
                **sampling_params,
            )
            response = response.choices[0].message.content.strip()
            score = cal_metrics(response)
            # print("LLM score: ", score)
            if score != "Invalid":
                return int(score)
        except Exception as e:
            print(f"Warning: DeepSeek API call failed: {e}")
    return 0


def normalize_answer(s):
    def remove_articles(text):
        return re.sub(r"\b(a|an|the)\b", " ", text)

    def white_space_fix(text):
        return " ".join(text.split())

    def remove_punc(text):
        exclude = set(string.punctuation)
        return "".join(ch for ch in text if ch not in exclude)

    def lower(text):
        return text.lower()

    return white_space_fix(remove_articles(remove_punc(lower(s))))


def em_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer == normalized_prediction:
            score = 1
            break
    return score


def subem_check(prediction, golden_answers):
    if isinstance(golden_answers, str):
        golden_answers = [golden_answers]
    normalized_prediction = normalize_answer(prediction)
    score = 0
    for golden_answer in golden_answers:
        golden_answer = normalize_answer(golden_answer)
        if golden_answer in normalized_prediction:
            score = 1
            break
    return score


def extract_solution(solution_str):
    """Extract the equation from the solution string."""
    answer_pattern = r"<answer>(.*?)</answer>"
    match = re.finditer(answer_pattern, solution_str, re.DOTALL)
    matches = list(match)

    # If there are 0  matches, return None
    if len(matches) < 1:
        return None

    # If there are 2 or more matches, return the last one
    return matches[-1].group(1).strip()


def compute_score(question_str, solution_str, ground_truth, method="llmjudge", format_score=0.0, score=1.0):
    """The scoring function for exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'llmjudge' and 'confidence'
        format_score: the score for the format
        score: the score for the correct answer
    """
    answer = extract_solution(solution_str=solution_str)

    if answer is None:
        return 0
    else:
        answer_score = em_check(answer, ground_truth["target"])
        if method=="llmjudge" and answer_score!=1:
            answer_score = LLM_judge_score(question_str, answer, ground_truth["target"])
        if answer_score:
            return score
        else:
            return format_score


def compute_score_subem(solution_str, ground_truth, method="strict", format_score=0.0, score=1.0):
    """The scoring function for substring exact match (EM).

    Args:
        solution_str: the solution text
        ground_truth: the ground truth
        method: the method to extract the solution, choices are 'strict' and 'flexible'
        format_score: the score for the format
        score: the score for the correct answer
    """
    answer = extract_solution(solution_str=solution_str)

    if answer is None:
        return 0
    else:
        if subem_check(answer, ground_truth["target"]):
            return score
        else:
            return format_score
