# Limitations and future work

* **Real-data accuracy is modest.** ST-GCN is now fine-tuned on real store CCTV (PoseLift, 41 shoplifting
  videos): 69.6% balanced accuracy, 5.5% false alarm rate per 2 s window, frame AUC 0.71 (pretrained STG-NF:
  0.785). At ~3 false alerts per hour pose alone flagged 7 of 41 thefts. One store, few clips: see
  [Real data](real-data.md). DAMAGE is still learned from synthetic data only.
* **Cross-camera identity.** The simulator keeps a customer's track id across cameras; real stores need
  re-identification (clothes / gait, not faces) or camera hand-over zones. Unlinked incidents are linked by staff.
* **Virtual cart in real mode.** Pick events come from the simulator; with real cameras they need the v1 Step 4
  product detector fine-tuned on the store's products (`cv/deep/`).
* **Crowds and occlusion.** Pose degrades when people overlap or are small; such people are blurred but not analysed.
* **Fairness.** No evaluation across body types, clothing or disability yet.
* **Security hardening.** Demo PINs, no TLS, single store in the seed. Multi-store works in the schema but is
  not exercised by the UI.
* **Future:** TensorRT on Jetson Nano/Orin, RTSP auto-discovery, retention job for clips, SMS/WhatsApp silent
  alerts in Hindi, per-store threshold auto-tuning from staff decisions (FALSE_POSITIVE labels are free training data).
