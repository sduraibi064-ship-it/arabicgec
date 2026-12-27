# Data
No data are stored in this repository. `scripts/get_data.sh` clones the CAMeL Lab `arabic-gec` repository
(https://github.com/CAMeL-Lab/arabic-gec) and copies:
- QALB-2014 / QALB-2015 shared-task data, release 0.9.1 (licence: internal research and evaluation only, no redistribution;
  cite Mohit et al. 2014 and Rozovskaya et al. 2015);
- ZAEBUC v1.0 test M2 file (CC BY-NC-SA 4.0; cite Habash and Palfreyman 2022);
- the CAMeL Lab word alignments (`alignments/modeling/qalb14`) used to derive training tags, and the M2 edit files.
Splits: QALB-2014 train (last 1,000 sentences held out for epoch selection and temperatures), QALB-2014 dev
(calibration set), QALB-2014 test, QALB-2015 L1 test, QALB-2015 L2 test, ZAEBUC test.
