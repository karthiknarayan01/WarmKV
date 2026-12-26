"""Turn the measured numbers into a short Markdown report."""

from pathlib import Path


def write_report(results: dict, path: Path) -> None:
    """Write whatever is there. Parts that did not run yet are left out."""
    machine, settings = results["machine"], results["settings"]
    lines = [
        "# Benchmark report",
        "",
        f"{machine['chip']}, {machine['memory_gigabytes']} GB memory, {machine['date']}",
        "",
        f"Model: `{settings['model']}`. KV memory: {settings['kv_gigabytes']} GB per server. "
        f"MLX {machine['mlx']}, vLLM {machine['vllm'] or 'not installed'}.",
    ]
    if "agents" in results:
        lines += ["", "## Agents that pause for tools", "", *_server_table(results["agents"])]
    if "rush" in results:
        lines += ["", "## Many requests at once", "", *_server_table(results["rush"])]
    if "techniques" in results:
        techniques = results["techniques"]
        lines += ["", "## What each technique adds", "", *_speed_table(techniques["speed"])]
        lines += ["", "## Quality after compression", ""]
        lines += _table(
            ["KV cache", "Perplexity", "Same best token"],
            [
                [name, f"{row['perplexity']:.3f}", f"{row['same_best_token']:.1%}"]
                for name, row in techniques["compression"].items()
            ],
        )
    if "guessing" in results:
        lines += ["", "## Guessing ahead", "", *_guessing_table(results["guessing"])]
    if "guessing-vllm" in results:
        lines += ["", "## Guessing ahead next to vLLM", ""]
        lines += _guessing_table(results["guessing-vllm"])
    if "rows" in results:
        lines += ["", "## Time per step", "", *_row_table(results["rows"])]
    path.write_text("\n".join(lines) + "\n")


def _server_table(servers: dict[str, dict]) -> list[str]:
    header = ["Server", "Resume wait p50", "p95", "First wait p50", "Total", "Reply tokens/s"]
    seconds = ["resume_wait_p50", "resume_wait_p95", "first_wait_p50", "total_seconds"]
    rows = []
    for name, row in servers.items():
        if "error" in row:
            rows.append([name, "failed", "", "", "", ""])
        else:
            speed = f"{row['reply_tokens_per_second']:.1f}"
            rows.append([name, *(_seconds(row[key]) for key in seconds), speed])
    return _table(header, rows)


def _speed_table(rows: dict[str, dict]) -> list[str]:
    return _table(
        ["", "Reply tokens/s", "Mean first wait", "Longest gap"],
        [
            [
                name,
                f"{row['reply_tokens_per_second']:.1f}",
                _seconds(row["mean_first_wait"]),
                _seconds(row["longest_gap"]),
            ]
            for name, row in rows.items()
        ],
    )


def _guessing_table(rows: dict[str, dict]) -> list[str]:
    lines = []
    for name, row in rows.items():
        if "error" in row:
            lines.append([name, "failed", "", ""])
        else:
            lines.append([name, *(f"{row[key]:.1f}" for key in ("middle", "lowest", "highest"))])
    return _table(["Reply tokens/s", "Middle", "Lowest", "Highest"], lines)


def _row_table(seconds: dict[str, float]) -> list[str]:
    return _table(
        ["Rows", "Step", "Per row"],
        [
            [rows, f"{value * 1000:.1f} ms", f"{value * 1000 / int(rows):.2f} ms"]
            for rows, value in seconds.items()
        ],
    )


def _seconds(value: float) -> str:
    return "-" if value != value else f"{value:.2f} s"  # Only NaN is not equal to itself.


def _table(header: list[str], rows: list[list[str]]) -> list[str]:
    lines = [header, ["---"] * len(header), *rows]
    return ["| " + " | ".join(line) + " |" for line in lines]
