# E2E

- The fake mic is a Chromium launch flag (`--use-file-for-fake-audio-capture=…%noloop`), so a spec file can speak only one sentence: set it with a top-level `test.use`.
- Assert plumbing (bubbles, marker kept out of the reply, audio, back to "Listening…"), not reply quality: that is the eval's job.
