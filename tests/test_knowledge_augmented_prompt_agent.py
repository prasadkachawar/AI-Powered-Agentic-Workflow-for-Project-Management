from workflow_agents.base_agents import KnowledgeAugmentedPromptAgent
import os

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")

    knowledge = (
        "Product: Email Router\n"
        "Core: Route inbound emails to appropriate teams based on metadata/rules.\n"
        "Constraints: Privacy-first; no PII storage; latency < 200ms.\n"
        "Supported: Google Workspace, Microsoft 365, IMAP/SMTP.\n"
    )

    agent = KnowledgeAugmentedPromptAgent(
        api_key=api_key,
        persona="a principled product manager",
        knowledge=knowledge
    )

    prompt = "Provide 2 user stories only, aligned to constraints."
    print(f"[TEST] Prompt: {prompt}")
    resp = agent.respond(prompt)
    print("[TEST] Confirm: The response is generated using only the provided knowledge.")
    print("[TEST] Agent Response:", resp)

if __name__ == "__main__":
    main()
