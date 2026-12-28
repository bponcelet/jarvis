# Speaker identification on synthetic voices (M3-04)

`jarvis eval speakers`: each Kokoro sample against every voice's profile (the mean of its 3 best cosines over the other sentences' samples), decided as a turn is. *Recognised / close / wrong / missed*: at the threshold and margin. *Strangers*: with its own voice left out, a voice taken for it. *1% strangers*: the lowest threshold where at most 1% of strangers pass, and the recognition there. A signal: the family session (`jarvis eval speakers --live`) calibrates. *Household of 4*: the same on 400 random households of 4 voices, at the threshold: members recognised / strangers taken / members taken for another.

| Date (UTC) | Model | Voices | Threshold | Margin | Condition | Recognised | Close | Wrong | Missed | Strangers | EER | 1% strangers from | Recognised there | Household of 4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-12T08:28 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn512 | 50 | 0.65 | 0.10 | clean | 97.2% | 2.4% | 0.0% | 0.4% | 2.0% | 1.6% at 0.69 | 0.69 | 95.6% | 99.5% / 0.15% / 0.0% |
| 2026-12-12T08:28 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn512 | 50 | 0.65 | 0.10 | noisy | 6.4% | 0.0% | 0.0% | 93.6% | 0.0% | 11.6% at 0.43 | 0.50 | 61.6% | 6.1% / 0.00% / 0.0% |
| 2026-12-28T14:16 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn512 | 50 | 0.65 | 0.10 | clean | 97.2% | 2.4% | 0.0% | 0.4% | 2.0% | 1.6% at 0.69 | 0.69 | 95.6% | 99.5% / 0.15% / 0.0% |
| 2026-12-28T14:16 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn512 | 50 | 0.65 | 0.10 | noisy | 6.4% | 0.0% | 0.0% | 93.6% | 0.0% | 11.6% at 0.43 | 0.50 | 61.6% | 6.1% / 0.00% / 0.0% |
