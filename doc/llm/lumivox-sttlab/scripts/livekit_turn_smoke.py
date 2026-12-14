"""Offline LiveKit Agents 1.9.5 test job; requires acceptance of the LiveKit Model License."""

import sys
import asyncio
import mimetypes


async def main(snapshot_dir: str, final: str) -> None:
    from livekit.agents import llm
    from livekit.agents.testing import fake_job_context

    from lumivox_sttlab.livekit_turn import Multilingual

    if not final.strip():
        raise ValueError("expected a cumulative segment final")
    with fake_job_context():
        context = llm.ChatContext()
        context.add_message(role="user", content=final)
        messages = [(m.role, m.text_content) for m in context.messages() if m.text_content]
        detector = await asyncio.to_thread(Multilingual, snapshot_dir)
        threshold = detector.threshold("ru")
        if threshold is None:
            raise RuntimeError("Russian threshold unavailable")
        probability = await asyncio.to_thread(detector.score, messages)
        print(f"ru threshold={threshold} score={probability}")


if __name__ == "__main__":
    mimetypes.knownfiles = []
    mimetypes.init()
    asyncio.run(main(*sys.argv[1:]))
