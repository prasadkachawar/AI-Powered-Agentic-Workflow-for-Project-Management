# agentic_workflow.py

import os
from typing import List

from workflow_agents.base_agents import (
    ActionPlanningAgent,
    KnowledgeAugmentedPromptAgent,
    EvaluationAgent,
    RoutingAgent,
    Route,
)

# ----------------------------
# Environment & Inputs
# ----------------------------
OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "")
if not OPENAI_API_KEY:
    raise EnvironmentError("Set OPENAI_API_KEY in your environment.")

PRODUCT_SPEC_PATH = "Product-Spec-Email-Router.txt"
with open(PRODUCT_SPEC_PATH, "r", encoding="utf-8") as f:
    product_spec = f.read()

# ----------------------------
# Personas & Knowledge (adapt/complete per project doc)
# ----------------------------

# Action planning knowledge:
knowledge_action_planning = (
    "You extract concrete, atomic, imperative steps for a project planning workflow. "
    "Focus on Email Router: user stories, product features, and engineering tasks."
)

# Product Manager
persona_product_manager = "a senior product manager specializing in email systems"
knowledge_product_manager_base = (
    "You will write only user stories for the Email Router. "
    "Use the structure: As a [type of user], I want [an action or feature] so that [benefit/value]. "
    "Keep each story precise, de-duplicated, and aligned with the product constraints."
)
knowledge_product_manager = knowledge_product_manager_base + "\n\nPRODUCT SPEC BELOW:\n" + product_spec

# Program Manager
persona_program_manager = "a program manager who structures product features into clear specifications"
knowledge_program_manager = (
    "You will produce only product features in the following structure:\n"
    "Feature Name: <name>\n"
    "Description: <1-2 sentence description>\n"
    "Key Functionality: <bulleted list>\n"
    "User Benefit: <1 sentence benefit>\n"
    "Focus on Email Router and align to user stories."
)

# Development Engineer
persona_dev_engineer = "a development engineer responsible for delivery planning"
knowledge_dev_engineer = (
    "You will produce only engineering tasks in the following structure:\n"
    "Task ID: <unique id>\n"
    "Task Title: <short title>\n"
    "Related User Story: <quote or ID>\n"
    "Description: <2-3 sentences>\n"
    "Acceptance Criteria: <bulleted list>\n"
    "Estimated Effort: <S/M/L or story points>\n"
    "Dependencies: <bulleted list>\n"
    "Focus on Email Router MVP and non-functional constraints."
)

# Evaluation Personas & Criteria
persona_pm_eval = "You are an evaluation agent that checks the answers of other worker agents"
criteria_pm = (
    "The answer should be stories that follow the following structure: "
    "As a [type of user], I want [an action or feature] so that [benefit/value]."
)

persona_program_manager_eval = (
    "You are an evaluation agent for program features. You verify structure and clarity."
)
criteria_program_manager = (
    "Each feature must follow this structure:\n"
    "Feature Name: ...\n"
    "Description: ...\n"
    "Key Functionality: ...\n"
    "User Benefit: ..."
)

persona_dev_engineer_eval = (
    "You are an evaluation agent for engineering tasks. Ensure completeness and testability."
)
criteria_dev_engineer = (
    "Each task must follow this structure:\n"
    "Task ID: ...\n"
    "Task Title: ...\n"
    "Related User Story: ...\n"
    "Description: ...\n"
    "Acceptance Criteria: ...\n"
    "Estimated Effort: ...\n"
    "Dependencies: ..."
)

# ----------------------------
# Instantiate Agents
# ----------------------------
action_planning_agent = ActionPlanningAgent(api_key=OPENAI_API_KEY)

product_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    api_key=OPENAI_API_KEY,
    persona=persona_product_manager,
    knowledge=knowledge_product_manager
)

program_manager_knowledge_agent = KnowledgeAugmentedPromptAgent(
    api_key=OPENAI_API_KEY,
    persona=persona_program_manager,
    knowledge=knowledge_program_manager
)

dev_engineer_knowledge_agent = KnowledgeAugmentedPromptAgent(
    api_key=OPENAI_API_KEY,
    persona=persona_dev_engineer,
    knowledge=knowledge_dev_engineer
)

product_manager_eval_agent = EvaluationAgent(
    api_key=OPENAI_API_KEY,
    persona=persona_pm_eval,
    evaluation_criteria=criteria_pm,
    agent_to_evaluate=product_manager_knowledge_agent,
    max_interactions=3
)

program_manager_eval_agent = EvaluationAgent(
    api_key=OPENAI_API_KEY,
    persona=persona_program_manager_eval,
    evaluation_criteria=criteria_program_manager,
    agent_to_evaluate=program_manager_knowledge_agent,
    max_interactions=3
)

dev_engineer_eval_agent = EvaluationAgent(
    api_key=OPENAI_API_KEY,
    persona=persona_dev_engineer_eval,
    evaluation_criteria=criteria_dev_engineer,
    agent_to_evaluate=dev_engineer_knowledge_agent,
    max_interactions=3
)

# ----------------------------
# Support Functions (for routing)
# ----------------------------
def product_manager_support_function(step: str) -> str:
    """
    Accepts a step, gets response from PM Knowledge Agent,
    evaluates with PM Evaluation Agent, and returns final validated response string.
    """
    result = product_manager_eval_agent.evaluate(step)
    return result["final_response"]

def program_manager_support_function(step: str) -> str:
    result = program_manager_eval_agent.evaluate(step)
    return result["final_response"]

def development_engineer_support_function(step: str) -> str:
    result = dev_engineer_eval_agent.evaluate(step)
    return result["final_response"]

# ----------------------------
# Routing Agent
# ----------------------------
routing_agent = RoutingAgent(api_key=OPENAI_API_KEY)
routing_agent.agents = [
    Route(
        name="Product Manager",
        description="Responsible for defining product personas and user stories only.",
        func=product_manager_support_function
    ),
    Route(
        name="Program Manager",
        description="Responsible for structuring product features and specifications only.",
        func=program_manager_support_function
    ),
    Route(
        name="Development Engineer",
        description="Responsible for detailed engineering tasks, acceptance criteria, and dependencies only.",
        func=development_engineer_support_function
    ),
]

# ----------------------------
# Main Workflow
# ----------------------------
def main():
    workflow_prompt = (
        "Create a complete plan for the Email Router project. "
        "Break the work into steps that will:\n"
        "1) Generate user stories (PM)\n"
        "2) Translate stories into structured product features (Program Manager)\n"
        "3) Produce detailed engineering tasks with acceptance criteria (Dev)\n"
        "Output each as the responsible role’s deliverable."
    )

    print("[WORKFLOW] Generating action plan...")
    workflow_steps: List[str] = action_planning_agent.extract_steps_from_prompt(workflow_prompt)
    print("[WORKFLOW] Steps extracted:")
    for i, s in enumerate(workflow_steps, start=1):
        print(f"  {i}. {s}")

    print("\n[WORKFLOW] Executing steps...")
    completed_steps: List[str] = []
    for i, step in enumerate(workflow_steps, start=1):
        print(f"\n[STEP {i}] {step}")
        try:
            result = routing_agent.route(step)
            completed_steps.append(result)
            print(f"[STEP {i}] Result:\n{result}")
        except Exception as e:
            print(f"[STEP {i}] ERROR: {e}")
            completed_steps.append(f"[ERROR] {e}")

    print("\n[WORKFLOW] Final Output (last step or consolidated):")
    for i, content in enumerate(completed_steps, start=1):
        print(f"\n=== Completed Step {i} Output ===\n{content}\n")

if __name__ == "__main__":
    main()
