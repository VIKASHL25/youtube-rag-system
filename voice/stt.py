from faster_whisper import WhisperModel
whisper_model = WhisperModel(
    "tiny",
    device="cpu",
    compute_type="int8"
)
def speech_text(audio):
    segments, _ = whisper_model.transcribe(audio,beam_size=1, vad_filter=True)
    return " ".join(seg.text for seg in segments)