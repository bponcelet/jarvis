from jarvis.__main__ import main


def test_cli_points_to_tickets(capsys) -> None:  # type: ignore[no-untyped-def]
    assert main(["check"]) == 1
    assert "docs/tickets/prototype.md" in capsys.readouterr().out
