"""Optional LLM integration point with a deterministic no-key fallback."""


def summarize_events(events):
    if not events:
        return "No proximity events were flagged by the configured heuristic."
    lines = ["Scene review summary:"]
    
    for index, event in enumerate(events, start=1):
        lines.append(
            f'{index}. Potential proximity between {event["object_1"]} and '
            f'{event["object_2"]}; image-space separation '
            f'{event["distance_pixels"]} px. Human review recommended.'
        )
    return "\n".join(lines)
