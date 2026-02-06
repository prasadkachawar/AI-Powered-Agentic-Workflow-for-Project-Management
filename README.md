# AI-Powered Agentic Workflow for Project Management

This repository implements a multi-agent toolkit and an orchestration workflow that generates a complete plan for the **Email Router** project: user stories, product features, and engineering tasks.

## Features
- Six agent classes (`DirectPromptAgent`, `AugmentedPromptAgent`, `KnowledgeAugmentedPromptAgent`, `EvaluationAgent`, `RoutingAgent`, `ActionPlanningAgent`)
- Test scripts for each agent
- End-to-end `agentic_workflow.py` orchestration
- Embedding-based routing, iterative evaluation (temperature=0), and basic retries

## Setup
1. **Install dependencies**
   ```bash
   pip install -r requirements.txt
   ```

2. **Export your API key**
   ```bash
   export OPENAI_API_KEY=sk-...  # macOS/Linux
   # Windows PowerShell: $env:OPENAI_API_KEY="sk-..."
   ```

3. **Run tests**
   ```bash
   python tests/test_direct_prompt_agent.py
   python tests/test_augmented_prompt_agent.py
   python tests/test_knowledge_augmented_prompt_agent.py
   python tests/test_evaluation_agent.py
   python tests/test_routing_agent.py
   python tests/test_action_planning_agent.py
   ```

4. **Run the workflow**
   ```bash
   python agentic_workflow.py
   ```

## Notes
- All LLM calls use `gpt-3.5-turbo` per rubric. Embeddings use `text-embedding-3-large`.
- `EvaluationAgent` evaluation uses `temperature=0` for determinism.
- The workflow loads `Product-Spec-Email-Router.txt` into the Product Manager knowledge.

## GitHub Push (quick reference)
```bash
git init
git add .
git commit -m "Initial working Agentic Toolkit implementation"
git branch -M main
git remote add origin https://github.com/USERNAME/AI-Powered-Agentic-Workflow-for-Project-Management.git
git push -u origin main
```
