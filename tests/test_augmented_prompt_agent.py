from workflow_agents.base_agents import AugmentedPromptAgent
import os

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    agent = AugmentedPromptAgent(api_key=api_key, persona="a senior product manager for email systems")
    prompt = "List 3 top goals for an Email Router MVP."
    print(f"[TEST] Prompt: {prompt}")
    resp = agent.respond(prompt)
    print("[TEST] Comment: Uses persona + instructs model to forget previous context.")
    print("[TEST] Comment: Knowledge source is general model knowledge filtered by persona.")
    print("[TEST] Agent Response:", resp)

if __name__ == "__main__":
    main()
