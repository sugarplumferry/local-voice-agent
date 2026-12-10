# Evals

- `THRESHOLDS` in `scoring.py` are the quality gates. Don't loosen one to make a run pass without saying why in the commit message.
- A real conversation (or `dev.ps1 review`) shows a wrong or missed correction: add the case to `grammar_cases.jsonl`. It flags a Whisper hallucination: add the phrase to `_HALLUCINATION_PHRASES` in `services/whisper_stt.py`.
- `first_audio` starts when the audio reaches the server; the browser's VAD silence window (Silence slider) comes before it and is not included.
