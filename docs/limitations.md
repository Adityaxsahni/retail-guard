# Limitations and future work

* **Synthetic training data.** ST-GCN accuracy (98.6% / 96.3% noisy) is on stick figures. On real walking
  footage it raised false alarms. Needs real, consented, labelled clips (incl. damage with old cloth).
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
