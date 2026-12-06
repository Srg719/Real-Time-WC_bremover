# Security & Visual Privacy Policy

## Fail-Closed Visual Privacy Model
MatteShield is engineered around a **fail-closed** threat model: your raw room background must never be accidentally broadcast to a video call.

### Guarantees
1. **Local-Only Processing:** All AI inference (RobustVideoMatting ONNX + YuNet ONNX) runs 100% locally on your GPU (DirectML/CUDA) or CPU. Zero video frames or calibration profiles ever leave your machine.
2. **Pre-Flight Privacy Curtain:** While in `STANDBY` or during the 3-step `Background -> Face -> Body` calibration wizard, the virtual webcam output strictly sends the **Fail-Closed Privacy Curtain** — never raw camera frames.
3. **Zero-Leak Multi-Layer Filtering:**
   - Static Background Lab-space suppression (compensated for per-pixel sensor noise and mild auto-exposure drift)
   - Face/Body connected-component anchoring (drops detached background objects, posters, chairs, or people in doorways)
   - Tight low-alpha floor (`alpha < 0.08 -> 0.0`) preventing faint translucent ghosting
4. **Absence & Fault Guard:** If you step away from the camera or if an inference exception occurs, MatteShield engages the clean replacement background / privacy curtain instead of falling back to raw video.

### Code & OS Hardening
- **No Deserialization RCE (CWE-502):** Saved `.npz` calibration profiles are loaded strictly with `allow_pickle=False`.
- **No SMB/NTLM Credential Leaks:** Custom background paths reject UNC/network shares (`\\server\share`, `//...`).
- **No Shell Injection:** Hardware probing uses fixed argument arrays without `shell=True`.
- **HTTPS-Only Model Fetching:** Official ONNX weights (`rvm_mobilenetv3_fp32.onnx`, `face_detection_yunet_2023mar.onnx`) are downloaded strictly over pinned `https://github.com/` URLs.

### Known Boundaries
- If lighting changes dramatically (e.g., turning off all room lights mid-call), re-run Step 1 (`Analyse Background`) so the static background model stays accurate.
- Calibration profiles stored under `calibration_profiles/` contain a median image of your empty room; `.gitignore` excludes them so they are never accidentally committed to GitHub.
