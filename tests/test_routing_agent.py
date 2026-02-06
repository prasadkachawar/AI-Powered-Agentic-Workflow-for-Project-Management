from workflow_agents.base_agents import RoutingAgent, Route
import os

def main():
    api_key = os.environ.get("OPENAI_API_KEY", "")
    router = RoutingAgent(api_key=api_key)

    def pm_func(q: str) -> str:
        return "[PM] Handling user stories and personas."

    def prog_func(q: str) -> str:
        return "[Program Manager] Producing structured features/spec."

    def dev_func(q: str) -> str:
        return "[Dev] Breaking down into detailed engineering tasks."

    router.agents = [
        Route(
            name="Product Manager",
            description="Responsible for defining product personas and user stories only.",
            func=pm_func
        ),
        Route(
            name="Program Manager",
            description="Responsible for structuring product features and specifications only.",
            func=prog_func
        ),
        Route(
            name="Development Engineer",
            description="Responsible for detailed engineering tasks, acceptance criteria, and dependencies only.",
            func=dev_func
        ),
    ]

    prompt = "Draft the key features for the Email Router that map to user stories."
    print(f"[TEST] Prompt: {prompt}")
    resp = router.route(prompt)
    print("[TEST] Routed Response:
", resp)

if __name__ == "__main__":
    main()
