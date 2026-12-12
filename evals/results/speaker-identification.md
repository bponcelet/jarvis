# Speaker identification on synthetic voices (M3-04)

`jarvis eval speakers`: each Kokoro sample against every voice's profile (the mean of its 3 best cosines, the sample itself left out), decided as a turn is. *Recognised / close / wrong / missed*: at the threshold and margin. *Strangers*: with its own voice left out, a voice taken for it. *1% strangers*: the lowest threshold where at most 1% of strangers pass, and the recognition there. A signal: the family session (`jarvis eval speakers --live`) calibrates. *Household of 4*: the same on 400 random households of 4 voices, at the threshold: members recognised / strangers taken.

| Date (UTC) | Model | Voices | Threshold | Margin | Condition | Recognised | Close | Wrong | Missed | Strangers | EER | 1% strangers from | Recognised there | Household of 4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 2026-12-12T08:16 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn512 | 50 | 0.65 | 0.10 | clean | 93.6% | 6.0% | 0.0% | 0.4% | 5.2% | 2.8% at 0.70 | 0.75 | 78.8% | 99.2% / 0.41% |
| 2026-12-12T08:16 | Wespeaker/wespeaker-voxceleb-ecapa-tdnn512 | 50 | 0.65 | 0.10 | noisy | 6.4% | 0.0% | 0.0% | 93.6% | 0.0% | 14.0% at 0.44 | 0.52 | 54.0% | 6.1% / 0.00% |
