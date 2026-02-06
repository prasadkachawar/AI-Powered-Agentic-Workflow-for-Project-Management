from workflow_agents.base_agents import ActionPlanningAgent
import os

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    agent = ActionPlanningAgent(api_key=api_key)

    prompt = "Plan the workflow to create a complete Email Router project plan including stories, features, and engineering tasks."
    print(f"[TEST] Prompt: {prompt}")
    steps = agent.extract_steps_from_prompt(prompt)
    print("[TEST] Extracted Steps:")
    for i, s in enumerate(steps, start=1):
        print(f"{i}. {s}")

if __name__ == "__main__":
    main()
