# Security & Visual Privacy Policy

## Fail-Closed Visual Privacy Model
**Real-Time-WC_bremover** is engineered around a **fail-closed** threat model: your raw room background must never be accidentally broadcast to a video call.

### Guarantees
1. **Local-Only Processing:** All AI inference (RobustVideoMatting ONNX + YuNet ONNX) runs 100% locally on your GPU (DirectML/CUDA) or CPU. Zero video frames or calibration profiles ever leave your machine.
2. **Pre-Flight Privacy Curtain:** While in `STANDBY` or during the 1-click `Background -> Face -> Body` auto-calibration, the virtual webcam output strictly sends the **OLED Camera Shield** — never raw camera frames.
3. **Zero-Leak Multi-Layer Filtering:**
   - Static Background Lab-space suppression (compensated for per-pixel sensor noise and mild auto-exposure drift)
   - Subject connected-component anchoring + Voronoi single-person privacy guard (drops detached objects and second humans)
   - Tight low-alpha floor (`alpha < 0.18 -> 0.0`) + exact background-colour hair unmixing
4. **Absence & Fault Guard:** If you step away from the camera or if an inference exception occurs, Real-Time-WC_bremover engages the clean replacement background / Camera Shield instead of falling back to raw video.

### Code & OS Hardening
- **No Deserialization RCE (CWE-502):** Saved `.npz` calibration profiles are loaded strictly with `allow_pickle=False`.
- **No SMB/NTLM Credential Leaks:** Custom background paths reject UNC/network shares (`\\server\share`, `//...`).
- **No Shell Injection:** Hardware probing uses fixed argument arrays without `shell=True`.
- **HTTPS-Only Model Fetching:** Official ONNX weights (`rvm_mobilenetv3_fp32.onnx`, `face_detection_yunet_2023mar.onnx`) are downloaded strictly over pinned `https://github.com/` URLs.

### Known Boundaries
- If lighting changes dramatically (e.g., turning off all room lights mid-call), re-run Step 1 (`Analyse Background`) so the static background model stays accurate.
- Calibration profiles stored under `calibration_profiles/` contain a median image of your empty room; `.gitignore` excludes them so they are never accidentally committed to GitHub.
