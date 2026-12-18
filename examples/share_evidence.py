"""Share a regression test while keeping its result tied to the tested patch."""

import asyncio

from src.gate import GateAgent


async def main():
    gate = GateAgent(task_id="empty-input", selection_mode="deterministic")
    source = gate.branch_port("conservative")
    await source.propose(
        type="FACT",
        content="test_empty_input checks the empty-input edge case.",
        evidence=["tests/test_parser.py::test_empty_input"],
        repo_revision="patch-a",
        portable_across_revisions=True,
    )
    await source.propose(
        type="OBSERVED",
        content="The test passed on patch A.",
        evidence=["test-run-1"],
        repo_revision="patch-a",
    )

    for revision in ("patch-a", "patch-b"):
        context = await gate.render_for(
            role="planner", branch_id="exploratory", repo_revision=revision,
            current_task="Check the empty-input edge case.",
        )
        print(f"Exploratory branch at {revision}:")
        print(context)


if __name__ == "__main__":
    asyncio.run(main())
