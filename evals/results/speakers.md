# Speaker embeddings (M3-02)

`jarvis eval speakers`: Kokoro voices say the same sentences, clean and with white noise at 10 dB, in memory. *Identified*: the closest other sample is of the same voice (noisy samples against the clean ones). *EER*: equal error rate over all pairs. *At threshold*: same-voice pairs refused / other-voice pairs accepted at `speaker_id.threshold`. A signal, not a target: the family session (M3-10) is the target.

| Date (UTC) | Model | Voices | Sentences | Clean identified | Clean EER | Noisy identified | Noisy EER | Threshold | Clean at threshold | Noisy at threshold | Embedding (median) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-11T21:14 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn512 | 50 | 5 | 98.0% | 0.4% at 0.57 | 92.4% | 2.8% at 0.32 | 0.75 | 33.8% / 0.0% | 100.0% / 0.0% | 12.9 ms |
| 2026-12-12T06:47 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn512 | 50 | 5 | 98.0% | 0.4% at 0.57 | 92.4% | 2.8% at 0.32 | 0.50 | 0.0% / 1.0% | 40.3% / 0.1% | 32.8 ms (CPU shared with the test suite) |
