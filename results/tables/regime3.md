# Table 4 — speech-adjacent robustness (SLURP / Whisper tiny.en; synthetic noise on the text tasks)

| Dataset | ASR | Model | corpus WER | acc (gold) | acc (ASR) | Δ | wer=0 | 0<wer≤.2 | .2<wer≤.5 | wer>.5 |
|---|---|---|---|---|---|---|---|---|---|---|
| slurp | whisper-tiny.en | cnm (fulltrain protos) | 43.0% | 78.60 | 51.74 | -26.86 | 78.29 (n=3519) | 68.68 (n=1775) | 51.25 (n=3721) | 21.76 (n=4058) |
| slurp | whisper-tiny.en | cnm (20shot protos) | 43.0% | 78.80 | 51.79 | -27.01 | 78.52 (n=3519) | 68.73 (n=1775) | 51.14 (n=3721) | 21.81 (n=4058) |
| slurp | whisper-tiny.en | cnm+inv (fulltrain protos) | 43.0% | 79.04 | 54.31 | -24.73 | 78.57 (n=3519) | 70.14 (n=1775) | 54.88 (n=3721) | 25.85 (n=4058) |
| slurp | whisper-tiny.en | cnm+inv (20shot protos) | 43.0% | 78.96 | 54.34 | -24.62 | 78.66 (n=3519) | 70.59 (n=1775) | 54.66 (n=3721) | 25.85 (n=4058) |
| slurp | whisper-tiny.en | tfidf+lr | 43.0% | 81.96 | 58.42 | -23.54 | 81.36 (n=3519) | 75.61 (n=1775) | 61.92 (n=3721) | 27.82 (n=4058) |
| slurp | whisper-tiny.en | potion-8M+lr | 43.0% | 81.67 | 55.38 | -26.28 | 81.16 (n=3519) | 70.87 (n=1775) | 55.82 (n=3721) | 25.87 (n=4058) |
| slurp | whisper-tiny.en | anysimlite per-task (fulltrain protos) | 43.0% | 54.48 | 33.27 | -21.21 | 54.33 (n=3519) | 41.35 (n=1775) | 32.03 (n=3721) | 12.62 (n=4058) |
| slurp | whisper-tiny.en | anysimlite per-task (20shot protos) | 43.0% | 52.98 | 32.43 | -20.54 | 53.48 (n=3519) | 40.17 (n=1775) | 31.58 (n=3721) | 11.58 (n=4058) |
| snips | synthetic@0.2 | cnm (fulltrain protos) | 21.1% | 96.71 | 93.43 | -3.29 | 96.36 (n=110) | 96.27 (n=268) | 90.60 (n=298) | 83.33 (n=24) |
| snips | synthetic@0.2 | cnm (20shot protos) | 21.1% | 96.71 | 93.29 | -3.43 | 96.36 (n=110) | 96.27 (n=268) | 90.27 (n=298) | 83.33 (n=24) |
| snips | synthetic@0.2 | cnm+inv (fulltrain protos) | 21.1% | 96.57 | 93.71 | -2.86 | 97.27 (n=110) | 96.64 (n=268) | 91.28 (n=298) | 75.00 (n=24) |
| snips | synthetic@0.2 | cnm+inv (20shot protos) | 21.1% | 96.57 | 93.86 | -2.71 | 97.27 (n=110) | 97.01 (n=268) | 91.28 (n=298) | 75.00 (n=24) |
| snips | synthetic@0.2 | tfidf+lr | 21.1% | 97.00 | 94.57 | -2.43 | 96.36 (n=110) | 97.01 (n=268) | 92.95 (n=298) | 79.17 (n=24) |
| snips | synthetic@0.2 | potion-8M+lr | 21.1% | 95.14 | 90.29 | -4.86 | 92.73 (n=110) | 93.66 (n=268) | 88.26 (n=298) | 66.67 (n=24) |
| snips | synthetic@0.2 | anysimlite per-task (fulltrain protos) | 21.1% | 95.86 | 91.86 | -4.00 | 93.64 (n=110) | 94.03 (n=268) | 90.27 (n=298) | 79.17 (n=24) |
| snips | synthetic@0.2 | anysimlite per-task (20shot protos) | 21.1% | 95.86 | 91.71 | -4.14 | 93.64 (n=110) | 94.03 (n=268) | 89.93 (n=298) | 79.17 (n=24) |
| snips | synthetic@0.4 | cnm (fulltrain protos) | 39.9% | 96.71 | 85.86 | -10.86 | 100.00 (n=22) | 94.87 (n=78) | 86.68 (n=443) | 77.07 (n=157) |
| snips | synthetic@0.4 | cnm (20shot protos) | 39.9% | 96.71 | 85.71 | -11.00 | 100.00 (n=22) | 94.87 (n=78) | 86.46 (n=443) | 77.07 (n=157) |
| snips | synthetic@0.4 | cnm+inv (fulltrain protos) | 39.9% | 96.57 | 91.57 | -5.00 | 100.00 (n=22) | 100.00 (n=78) | 90.74 (n=443) | 88.54 (n=157) |
| snips | synthetic@0.4 | cnm+inv (20shot protos) | 39.9% | 96.57 | 91.57 | -5.00 | 100.00 (n=22) | 100.00 (n=78) | 90.74 (n=443) | 88.54 (n=157) |
| snips | synthetic@0.4 | tfidf+lr | 39.9% | 97.00 | 88.71 | -8.29 | 100.00 (n=22) | 97.44 (n=78) | 89.84 (n=443) | 79.62 (n=157) |
| snips | synthetic@0.4 | potion-8M+lr | 39.9% | 95.14 | 83.57 | -11.57 | 100.00 (n=22) | 92.31 (n=78) | 84.65 (n=443) | 73.89 (n=157) |
| snips | synthetic@0.4 | anysimlite per-task (fulltrain protos) | 39.9% | 95.86 | 86.00 | -9.86 | 100.00 (n=22) | 97.44 (n=78) | 86.68 (n=443) | 76.43 (n=157) |
| snips | synthetic@0.4 | anysimlite per-task (20shot protos) | 39.9% | 95.86 | 85.86 | -10.00 | 100.00 (n=22) | 97.44 (n=78) | 86.46 (n=443) | 76.43 (n=157) |
| atis | synthetic@0.2 | cnm (fulltrain protos) | 20.6% | 98.28 | 95.82 | -2.46 | 98.13 (n=107) | 96.71 (n=334) | 94.94 (n=356) | 82.35 (n=17) |
| atis | synthetic@0.2 | cnm (20shot protos) | 20.6% | 98.28 | 95.70 | -2.58 | 98.13 (n=107) | 96.71 (n=334) | 94.66 (n=356) | 82.35 (n=17) |
| atis | synthetic@0.2 | cnm+inv (fulltrain protos) | 20.6% | 98.28 | 96.31 | -1.97 | 97.20 (n=107) | 96.71 (n=334) | 96.07 (n=356) | 88.24 (n=17) |
| atis | synthetic@0.2 | cnm+inv (20shot protos) | 20.6% | 98.28 | 96.31 | -1.97 | 97.20 (n=107) | 96.71 (n=334) | 95.79 (n=356) | 94.12 (n=17) |
| atis | synthetic@0.2 | tfidf+lr | 20.6% | 97.05 | 94.84 | -2.21 | 96.26 (n=107) | 96.11 (n=334) | 93.26 (n=356) | 94.12 (n=17) |
| atis | synthetic@0.2 | potion-8M+lr | 20.6% | 97.79 | 93.98 | -3.81 | 99.07 (n=107) | 96.71 (n=334) | 89.89 (n=356) | 94.12 (n=17) |
| atis | synthetic@0.2 | anysimlite per-task (fulltrain protos) | 20.6% | 98.77 | 95.70 | -3.07 | 98.13 (n=107) | 95.81 (n=334) | 94.94 (n=356) | 94.12 (n=17) |
| atis | synthetic@0.2 | anysimlite per-task (20shot protos) | 20.6% | 98.77 | 95.70 | -3.07 | 98.13 (n=107) | 95.81 (n=334) | 94.94 (n=356) | 94.12 (n=17) |
| atis | synthetic@0.4 | cnm (fulltrain protos) | 39.5% | 98.28 | 89.80 | -8.48 | 91.67 (n=12) | 98.04 (n=102) | 91.28 (n=539) | 79.50 (n=161) |
| atis | synthetic@0.4 | cnm (20shot protos) | 39.5% | 98.28 | 89.56 | -8.72 | 91.67 (n=12) | 98.04 (n=102) | 90.91 (n=539) | 79.50 (n=161) |
| atis | synthetic@0.4 | cnm+inv (fulltrain protos) | 39.5% | 98.28 | 94.10 | -4.18 | 91.67 (n=12) | 98.04 (n=102) | 94.25 (n=539) | 91.30 (n=161) |
| atis | synthetic@0.4 | cnm+inv (20shot protos) | 39.5% | 98.28 | 94.10 | -4.18 | 91.67 (n=12) | 98.04 (n=102) | 94.25 (n=539) | 91.30 (n=161) |
| atis | synthetic@0.4 | tfidf+lr | 39.5% | 97.05 | 91.52 | -5.53 | 100.00 (n=12) | 95.10 (n=102) | 92.02 (n=539) | 86.96 (n=161) |
| atis | synthetic@0.4 | potion-8M+lr | 39.5% | 97.79 | 88.08 | -9.71 | 91.67 (n=12) | 98.04 (n=102) | 89.61 (n=539) | 76.40 (n=161) |
| atis | synthetic@0.4 | anysimlite per-task (fulltrain protos) | 39.5% | 98.77 | 93.49 | -5.28 | 91.67 (n=12) | 98.04 (n=102) | 93.14 (n=539) | 91.93 (n=161) |
| atis | synthetic@0.4 | anysimlite per-task (20shot protos) | 39.5% | 98.77 | 93.37 | -5.41 | 91.67 (n=12) | 98.04 (n=102) | 93.14 (n=539) | 91.30 (n=161) |
| sms_spam | synthetic@0.2 | cnm (fulltrain protos) | 20.0% | 99.10 | 97.67 | -1.44 | 100.00 (n=66) | 97.32 (n=261) | 97.21 (n=215) | 100.00 (n=15) |
| sms_spam | synthetic@0.2 | cnm (20shot protos) | 20.0% | 99.10 | 97.67 | -1.44 | 100.00 (n=66) | 97.32 (n=261) | 97.21 (n=215) | 100.00 (n=15) |
| sms_spam | synthetic@0.2 | cnm+inv (fulltrain protos) | 20.0% | 98.92 | 98.56 | -0.36 | 100.00 (n=66) | 98.85 (n=261) | 97.67 (n=215) | 100.00 (n=15) |
| sms_spam | synthetic@0.2 | cnm+inv (20shot protos) | 20.0% | 98.92 | 98.38 | -0.54 | 100.00 (n=66) | 98.47 (n=261) | 97.67 (n=215) | 100.00 (n=15) |
| sms_spam | synthetic@0.2 | tfidf+lr | 20.0% | 98.56 | 97.85 | -0.72 | 100.00 (n=66) | 98.47 (n=261) | 96.28 (n=215) | 100.00 (n=15) |
| sms_spam | synthetic@0.2 | potion-8M+lr | 20.0% | 98.38 | 97.85 | -0.54 | 100.00 (n=66) | 97.70 (n=261) | 97.21 (n=215) | 100.00 (n=15) |
| sms_spam | synthetic@0.2 | anysimlite per-task (fulltrain protos) | 20.0% | 99.28 | 98.92 | -0.36 | 100.00 (n=66) | 99.23 (n=261) | 98.14 (n=215) | 100.00 (n=15) |
| sms_spam | synthetic@0.2 | anysimlite per-task (20shot protos) | 20.0% | 99.28 | 98.92 | -0.36 | 100.00 (n=66) | 99.23 (n=261) | 98.14 (n=215) | 100.00 (n=15) |
| sms_spam | synthetic@0.4 | cnm (fulltrain protos) | 38.0% | 99.10 | 98.38 | -0.72 | 100.00 (n=13) | 100.00 (n=58) | 97.77 (n=404) | 100.00 (n=82) |
| sms_spam | synthetic@0.4 | cnm (20shot protos) | 38.0% | 99.10 | 98.38 | -0.72 | 100.00 (n=13) | 100.00 (n=58) | 97.77 (n=404) | 100.00 (n=82) |
| sms_spam | synthetic@0.4 | cnm+inv (fulltrain protos) | 38.0% | 98.92 | 98.38 | -0.54 | 100.00 (n=13) | 100.00 (n=58) | 98.02 (n=404) | 98.78 (n=82) |
| sms_spam | synthetic@0.4 | cnm+inv (20shot protos) | 38.0% | 98.92 | 98.38 | -0.54 | 100.00 (n=13) | 100.00 (n=58) | 98.02 (n=404) | 98.78 (n=82) |
| sms_spam | synthetic@0.4 | tfidf+lr | 38.0% | 98.56 | 96.05 | -2.51 | 100.00 (n=13) | 100.00 (n=58) | 94.80 (n=404) | 98.78 (n=82) |
| sms_spam | synthetic@0.4 | potion-8M+lr | 38.0% | 98.38 | 97.31 | -1.08 | 100.00 (n=13) | 98.28 (n=58) | 96.78 (n=404) | 98.78 (n=82) |
| sms_spam | synthetic@0.4 | anysimlite per-task (fulltrain protos) | 38.0% | 99.28 | 98.38 | -0.90 | 100.00 (n=13) | 100.00 (n=58) | 98.27 (n=404) | 97.56 (n=82) |
| sms_spam | synthetic@0.4 | anysimlite per-task (20shot protos) | 38.0% | 99.28 | 98.38 | -0.90 | 100.00 (n=13) | 100.00 (n=58) | 98.27 (n=404) | 97.56 (n=82) |
| ag_news | synthetic@0.2 | cnm (fulltrain protos) | 21.7% | 91.99 | 88.30 | -3.68 | 88.89 (n=9) | 89.04 (n=3477) | 87.64 (n=4095) | 94.74 (n=19) |
| ag_news | synthetic@0.2 | cnm (20shot protos) | 21.7% | 91.99 | 88.26 | -3.72 | 88.89 (n=9) | 88.96 (n=3477) | 87.64 (n=4095) | 94.74 (n=19) |
| ag_news | synthetic@0.2 | cnm+inv (fulltrain protos) | 21.7% | 91.70 | 88.79 | -2.91 | 100.00 (n=9) | 89.68 (n=3477) | 88.01 (n=4095) | 89.47 (n=19) |
| ag_news | synthetic@0.2 | cnm+inv (20shot protos) | 21.7% | 91.63 | 88.79 | -2.84 | 100.00 (n=9) | 89.62 (n=3477) | 88.06 (n=4095) | 89.47 (n=19) |
| ag_news | synthetic@0.2 | tfidf+lr | 21.7% | 92.33 | 90.84 | -1.49 | 88.89 (n=9) | 91.11 (n=3477) | 90.60 (n=4095) | 94.74 (n=19) |
| ag_news | synthetic@0.2 | potion-8M+lr | 21.7% | 88.41 | 86.53 | -1.88 | 88.89 (n=9) | 87.09 (n=3477) | 86.06 (n=4095) | 84.21 (n=19) |
| ag_news | synthetic@0.2 | anysimlite per-task (fulltrain protos) | 21.7% | 89.07 | 86.36 | -2.71 | 77.78 (n=9) | 87.00 (n=3477) | 85.76 (n=4095) | 100.00 (n=19) |
| ag_news | synthetic@0.2 | anysimlite per-task (20shot protos) | 21.7% | 89.07 | 86.33 | -2.74 | 77.78 (n=9) | 87.00 (n=3477) | 85.71 (n=4095) | 100.00 (n=19) |
| ag_news | synthetic@0.4 | cnm (fulltrain protos) | 40.7% | 91.99 | 83.96 | -8.03 | 0.00 (n=1) | 81.33 (n=75) | 84.71 (n=6558) | 79.19 (n=966) |
| ag_news | synthetic@0.4 | cnm (20shot protos) | 40.7% | 91.99 | 83.97 | -8.01 | 0.00 (n=1) | 80.00 (n=75) | 84.72 (n=6558) | 79.30 (n=966) |
| ag_news | synthetic@0.4 | cnm+inv (fulltrain protos) | 40.7% | 91.70 | 85.55 | -6.14 | 0.00 (n=1) | 82.67 (n=75) | 86.08 (n=6558) | 82.30 (n=966) |
| ag_news | synthetic@0.4 | cnm+inv (20shot protos) | 40.7% | 91.63 | 85.59 | -6.04 | 0.00 (n=1) | 82.67 (n=75) | 86.15 (n=6558) | 82.09 (n=966) |
| ag_news | synthetic@0.4 | tfidf+lr | 40.7% | 92.33 | 89.36 | -2.97 | 0.00 (n=1) | 85.33 (n=75) | 89.74 (n=6558) | 87.16 (n=966) |
| ag_news | synthetic@0.4 | potion-8M+lr | 40.7% | 88.41 | 83.58 | -4.83 | 0.00 (n=1) | 85.33 (n=75) | 84.00 (n=6558) | 80.64 (n=966) |
| ag_news | synthetic@0.4 | anysimlite per-task (fulltrain protos) | 40.7% | 89.07 | 82.89 | -6.17 | 0.00 (n=1) | 81.33 (n=75) | 83.35 (n=6558) | 80.02 (n=966) |
| ag_news | synthetic@0.4 | anysimlite per-task (20shot protos) | 40.7% | 89.07 | 82.83 | -6.24 | 0.00 (n=1) | 81.33 (n=75) | 83.26 (n=6558) | 80.12 (n=966) |
