"""Check that a test can transfer without transferring its verdict."""

import asyncio

from examples.share_evidence import main


def test_revision_scoped_delivery(capsys):
    asyncio.run(main())
    before, after = capsys.readouterr().out.split("Exploratory branch at patch-b:")
    assert "test_empty_input" in before and "test_empty_input" in after
    assert "test-run-1" in before and "test-run-1" not in after
