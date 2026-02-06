from workflow_agents.base_agents import DirectPromptAgent
import os

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    agent = DirectPromptAgent(api_key=api_key)
    prompt = "Explain what an Email Router product is in 2–3 sentences."
    print(f"[TEST] Prompt: {prompt}")
    resp = agent.respond(prompt)
    print("[TEST] Knowledge source: direct user prompt only (no system prompt).")
    print("[TEST] Agent Response:", resp)

if __name__ == "__main__":
    main()
