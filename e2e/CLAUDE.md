# E2E

Chromium's fake capture device plays a WAV as the mic (`--use-file-for-fake-audio-capture=…%noloop`, a launch flag, so one sentence per spec file via top-level `test.use`). `global-setup.js` checks `/health` and synthesizes every sentence in `sentences.js` with Speaches into `.audio/`. Tests read the server's WS messages (`helpers.watchApp`) and count `AudioBufferSourceNode.start` to prove playback. Assert plumbing (bubbles, marker kept out of the reply, audio, back to "Listening…"), not reply quality: that is the eval's job.
