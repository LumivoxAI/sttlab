"""Score the latest eight seconds of one current-turn PCM WAV."""

import sys
import wave

from lumivox_sttlab.smart_turn import SmartTurn


def main(model: str, wav: str) -> None:
    with wave.open(wav, "rb") as source:
        if (source.getnchannels(), source.getframerate(), source.getsampwidth()) != (1, 16_000, 2):
            raise ValueError("expected a mono 16 kHz PCM16 WAV")
        count = min(source.getnframes(), 8 * 16_000)
        source.setpos(source.getnframes() - count)
        pcm = source.readframes(count)
        if len(pcm) != 2 * count:
            raise ValueError("truncated WAV")
    print(SmartTurn(model).score(pcm))


if __name__ == "__main__":
    main(*sys.argv[1:])
