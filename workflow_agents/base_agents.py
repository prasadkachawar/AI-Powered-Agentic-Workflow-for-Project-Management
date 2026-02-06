# workflow_agents/base_agents.py

from __future__ import annotations
from typing import Callable, Dict, List, Optional, Any
from dataclasses import dataclass
import json
import math
import time

from openai import OpenAI


def cosine_similarity(v1: List[float], v2: List[float]) -> float:
    """Compute cosine similarity between two vectors."""
    if not v1 or not v2 or len(v1) != len(v2):
        return 0.0
    dot = sum(a * b for a, b in zip(v1, v2))
    norm1 = math.sqrt(sum(a * a for a in v1))
    norm2 = math.sqrt(sum(b * b for b in v2))
    if norm1 == 0 or norm2 == 0:
        return 0.0
    return dot / (norm1 * norm2)


def retry_openai(callable_fn: Callable[[], Any], retries: int = 3, backoff_sec: float = 1.5) -> Any:
    """Very light retry wrapper for transient API failures."""
    last_err = None
    for i in range(retries):
        try:
            return callable_fn()
        except Exception as e:
            last_err = e
            time.sleep(backoff_sec * (i + 1))
    raise last_err


# -------------------------------
# 1) DirectPromptAgent
# -------------------------------
class DirectPromptAgent:
    """
    Sends the user's prompt directly to the LLM as a user message.
    No system prompt. Returns only text content.
    """

    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def respond(self, prompt: str, temperature: float = 0.7) -> str:
        completion = retry_openai(lambda: self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "user", "content": prompt}
            ],
        ))
        return completion.choices[0].message.content.strip()


# -------------------------------
# 2) AugmentedPromptAgent
# -------------------------------
class AugmentedPromptAgent:
    """
    Uses a persona-setting system prompt and instructs the LLM to forget previous context.
    Returns only text content.
    """

    def __init__(self, api_key: str, persona: str, model: str = "gpt-3.5-turbo"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.persona = persona

    def respond(self, prompt: str, temperature: float = 0.7) -> str:
        system_prompt = (
            f"You are {self.persona}.\n"
            "Forget any previous conversation context and treat this as a new session.\n"
            "Respond concisely and helpfully in your role."
        )
        completion = retry_openai(lambda: self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
        ))
        return completion.choices[0].message.content.strip()


# -------------------------------
# 3) KnowledgeAugmentedPromptAgent
# -------------------------------
class KnowledgeAugmentedPromptAgent:
    """
    Uses persona + specific knowledge and instructs the LLM to use only that knowledge.
    Returns only text content.
    """

    def __init__(self, api_key: str, persona: str, knowledge: str, model: str = "gpt-3.5-turbo"):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.persona = persona
        self.knowledge = knowledge

    def respond(self, prompt: str, temperature: float = 0.7) -> str:
        system_prompt = (
            f"You are {self.persona}.\n"
            "Use only the knowledge provided below to answer. Do not use outside information.\n"
            "Forget any other context you may have seen.\n\n"
            f"=== KNOWLEDGE START ===\n{self.knowledge}\n=== KNOWLEDGE END ==="
        )
        completion = retry_openai(lambda: self.client.chat.completions.create(
            model=self.model,
            temperature=temperature,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
        ))
        return completion.choices[0].message.content.strip()


# -------------------------------
# 4) EvaluationAgent
# -------------------------------
class EvaluationAgent:
    """
    Iteratively gets a response from a worker agent, evaluates against criteria (temperature=0),
    and if needed, provides correction instructions to refine the answer.
    Returns a dict: { final_response, evaluation, iterations }.
    """

    def __init__(
        self,
        api_key: str,
        persona: str,
        evaluation_criteria: str,
        agent_to_evaluate: Any,
        max_interactions: int = 3,
        model: str = "gpt-3.5-turbo",
        include_score: bool = False
    ):
        self.client = OpenAI(api_key=api_key)
        self.model = model
        self.persona = persona
        self.criteria = evaluation_criteria
        self.worker = agent_to_evaluate
        self.max_interactions = max_interactions
        self.include_score = include_score  # optional enhancement

    def _evaluate_text(self, candidate: str) -> Dict[str, Any]:
        system_prompt = (
            f"{self.persona}\n"
            "You will evaluate a candidate answer against explicit criteria.\n"
            "Return a strict JSON object with the following fields:\n"
            "{\n"
            '  "meets_criteria": true|false,\n'
            '  "reasoning": "short rationale",\n'
            '  "correction_instructions": "actionable guidance for improving the answer"' +
            (',\n  "score": 0-100' if self.include_score else '') +
            "\n}"
        )

        user_prompt = (
            "Evaluation Criteria:\n"
            f"{self.criteria}\n\n"
            "Candidate Answer:\n"
            f"{candidate}\n\n"
            "Return JSON only."
        )

        completion = retry_openai(lambda: self.client.chat.completions.create(
            model=self.model,
            temperature=0,  # per rubric
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
        ))
        raw = completion.choices[0].message.content.strip()

        # Attempt to parse JSON response robustly.
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            # try to extract code fence if any
            try:
                start = raw.index("{")
                end = raw.rindex("}") + 1
                data = json.loads(raw[start:end])
            except Exception:
                data = {
                    "meets_criteria": False,
                    "reasoning": f"Failed to parse evaluation JSON. Raw: {raw}",
                    "correction_instructions": "Reformat as required."
                }
                if self.include_score and "score" not in data:
                    data["score"] = 0
        return data

    def evaluate(self, prompt: str) -> Dict[str, Any]:
        last_response = ""
        eval_result: Dict[str, Any] = {}
        for i in range(self.max_interactions):
            # First iteration uses original prompt; subsequent iterations use correction instructions.
            if i == 0:
                last_response = self.worker.respond(prompt)
            else:
                improvement_prompt = (
                    f"Revise your previous answer to meet the criteria.\n"
                    f"Original prompt:\n{prompt}\n\n"
                    f"Issues found:\n{eval_result.get('correction_instructions','')}\n\n"
                    "Return only the improved answer."
                )
                last_response = self.worker.respond(improvement_prompt)

            eval_result = self._evaluate_text(last_response)

            if bool(eval_result.get("meets_criteria", False)):
                return {
                    "final_response": last_response,
                    "evaluation": eval_result,
                    "iterations": i + 1
                }

        # If never met criteria, return the last attempt anyway.
        return {
            "final_response": last_response,
            "evaluation": eval_result,
            "iterations": self.max_interactions
        }


# -------------------------------
# 5) RoutingAgent
# -------------------------------
@dataclass
class Route:
    name: str
    description: str
    func: Callable[[str], str]


class RoutingAgent:
    """
    Uses embeddings to route a prompt to the best-matching agent function.
    Chooses via cosine similarity between the prompt embedding and each route description embedding.
    """

    def __init__(self, api_key: str):
        self.client = OpenAI(api_key=api_key)
        self.embedding_model = "text-embedding-3-large"
        self.agents: List[Route] = []
        self._desc_embeddings_cache: Dict[str, List[float]] = {}

    def _get_embedding(self, text: str) -> List[float]:
        emb = retry_openai(lambda: self.client.embeddings.create(
            model=self.embedding_model,
            input=text
        ))
        return emb.data[0].embedding

    def route(self, prompt: str) -> str:
        if not self.agents:
            raise ValueError("No routes configured on RoutingAgent.agents")

        prompt_emb = self._get_embedding(prompt)

        best_idx = -1
        best_score = -1.0

        for idx, route in enumerate(self.agents):
            if route.description not in self._desc_embeddings_cache:
                self._desc_embeddings_cache[route.description] = self._get_embedding(route.description)
            desc_emb = self._desc_embeddings_cache[route.description]
            score = cosine_similarity(prompt_emb, desc_emb)
            if score > best_score:
                best_score = score
                best_idx = idx

        chosen = self.agents[best_idx]
        # Call the selected route function
        return chosen.func(prompt)


# -------------------------------
# 6) ActionPlanningAgent
# -------------------------------
class ActionPlanningAgent:
    """
    Extracts and returns a clean list of actionable steps from a user prompt.
    """

    def __init__(self, api_key: str, model: str = "gpt-3.5-turbo"):
        self.client = OpenAI(api_key=api_key)
        self.model = model

    def extract_steps_from_prompt(self, prompt: str) -> List[str]:
        system_prompt = (
            "You are an expert action planning agent. "
            "Given a project brief, output a numbered list of concrete, atomic, imperative steps. "
            "No explanations. Each step should be concise and executable."
        )

        completion = retry_openai(lambda: self.client.chat.completions.create(
            model=self.model,
            temperature=0.2,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": prompt}
            ],
        ))
        text = completion.choices[0].message.content.strip()

        # Turn the model's list into a clean Python list of steps.
        steps: List[str] = []
        for line in text.splitlines():
            line = line.strip()
            if not line:
                continue
            # Normalize bullets and numbering
            # Remove common bullet characters
            if line[:2].isdigit() or (len(line) > 2 and line[0].isdigit()):
                # remove patterns like "1. ", "2) ", "10) "
                line = line.split(" ", 1)[-1] if " " in line else line
                line = line.replace(").", ".").replace(")", "").lstrip(".").strip()
            line = line.lstrip("-•").strip()
            if line:
                steps.append(line)
        return steps
