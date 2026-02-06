from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent, EvaluationAgent
import os

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")

    knowledge = (
        "You MUST express user stories strictly as:
"
        "As a [type of user], I want [an action or feature] so that [benefit/value].
"
        "Context: Email Router MVP."
    )
    worker = KnowledgeAugmentedPromptAgent(
        api_key=api_key,
        persona="a product manager focusing on story clarity",
        knowledge=knowledge
    )

    criteria = "The answer should be stories that follow the following structure: As a [type of user], I want [an action or feature] so that [benefit/value]."

    eval_agent = EvaluationAgent(
        api_key=api_key,
        persona="You are an evaluation agent that checks the answers of other worker agents",
        evaluation_criteria=criteria,
        agent_to_evaluate=worker,
        max_interactions=3,
        include_score=True
    )

    prompt = "Give 2 user stories for the Email Router MVP."
    print(f"[TEST] Prompt: {prompt}")
    result = eval_agent.evaluate(prompt)
    print("[TEST] Evaluation Result (dict):")
    print(result)

if __name__ == "__main__":
    main()
