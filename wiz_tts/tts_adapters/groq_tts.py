from typing import AsyncIterator
import asyncio

# Groq returns 48kHz audio
SAMPLE_RATE = 48000

async def generate_speech(
    text: str,
    voice: str = "troy",
    instructions: str = "",
    model: str = "canopylabs/orpheus-v1-english",
) -> AsyncIterator[bytes]:
    """
    Generate speech from text using Groq's Orpheus TTS API.

    Orpheus supports vocal directions in text like [cheerful], [sad], [whisper], etc.
    Example: "Welcome! [cheerful] This is exciting news."

    Args:
        text: The text to convert to speech (supports vocal direction tags)
        voice: The voice to use (English: autumn, diana, hannah, austin, daniel, troy)
                                (Arabic: fahad, sultan, lulwa, noura)
        instructions: Voice style instructions (not used by Groq Orpheus)
        model: The TTS model to use (canopylabs/orpheus-v1-english or canopylabs/orpheus-arabic-saudi)

    Returns:
        An async iterator of audio chunks
    """
    from groq import Groq

    client = Groq()

    response = client.audio.speech.create(
        model=model,
        voice=voice,
        response_format="wav",
        input=text,
    )

    # Convert synchronous iterator to asynchronous iterator
    for chunk in response.iter_bytes(1024 * 8):
        yield chunk
        # Small delay to allow other tasks to run
        await asyncio.sleep(0)
