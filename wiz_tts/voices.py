"""Voice configuration for TTS adapters."""

# Mapping of voices to their respective adapters
VOICE_ADAPTERS = {}

# Groq Orpheus voices
# English voices (canopylabs/orpheus-v1-english)
GROQ_ENGLISH_VOICES = [
    "autumn",
    "diana",
    "hannah",
    "austin",
    "daniel",
    "troy",
]

# Arabic Saudi dialect voices (canopylabs/orpheus-arabic-saudi)
GROQ_ARABIC_VOICES = [
    "fahad",
    "sultan",
    "lulwa",
    "noura",
]

# Combined Groq voices
GROQ_VOICES = GROQ_ENGLISH_VOICES + GROQ_ARABIC_VOICES

# OpenAI voices
OPENAI_VOICES = [
    "alloy", "ash", "ballad", "coral", "echo", "fable",
    "onyx", "nova", "sage", "shimmer", "verse"
]

# Build the voice adapter mappings
for voice in GROQ_VOICES:
    VOICE_ADAPTERS[voice] = "groq_tts"

for voice in OPENAI_VOICES:
    VOICE_ADAPTERS[voice] = "openai_tts"

# Model overrides for specific adapters (default for groq_tts)
MODEL_OVERRIDES = {
    "groq_tts": "canopylabs/orpheus-v1-english"
}

# Voice-specific model overrides (Arabic voices need the Arabic model)
VOICE_MODEL_OVERRIDES = {
    voice: "canopylabs/orpheus-arabic-saudi" for voice in GROQ_ARABIC_VOICES
}
