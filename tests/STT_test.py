from faster_whisper import WhisperModel
import time

model = WhisperModel(
    "small",
    device="cuda",
    compute_type="int8_float16"
)
start = time.time()

segments, info = model.transcribe(
    "english.m4a",
    beam_size=1
)

print("Language:", info.language)

for segment in segments:
    print(segment.text)

print("Time:", time.time() - start)