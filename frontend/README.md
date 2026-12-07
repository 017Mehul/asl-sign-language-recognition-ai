# Frontend-only ASL recognition

This static frontend runs sign recognition directly in the browser. It does not call the FastAPI backend for camera frames, predictions, sentence editing, or speech.

## Model files

- Keep the original Keras model at `../models/asl_model.h5`.
- Keep the output label order at `../models/labels.json`.
- GitHub Actions converts the H5 model to TensorFlow.js format and commits generated files into `frontend/models/asl_tfjs/`.
- The browser loads `./models/asl_tfjs/model.json`; the generated binary weight shards must sit beside it.

The conversion workflow runs when `models/asl_model.h5` or the conversion workflow changes. It can also be started manually from **GitHub → Actions → Convert ASL model for browser → Run workflow**.

## Deploy to Vercel

1. Import `017Mehul/asl-sign-language-recognition-ai` into Vercel.
2. Set **Root Directory** to `frontend`.
3. Use the framework preset **Other**; leave build and output commands empty so Vercel serves the static HTML and model files.
4. Deploy after the conversion workflow succeeds and the generated files appear under `frontend/models/asl_tfjs/`.
5. Open the HTTPS deployment, allow camera permission, and test multiple letters.

Camera access requires HTTPS or localhost. The first visit downloads the model and MediaPipe's hand-landmarker asset. After that, inference is performed locally in the browser; sentence text is stored in that browser's local storage, and speech uses the device's browser speech synthesis.

## Important model compatibility note

The conversion workflow verifies that the source labels are A–Z and creates TensorFlow.js files, but it cannot guarantee identical accuracy across the Python MediaPipe and browser MediaPipe runtimes. Validate predictions with a real webcam after deployment. This project classifies static alphabet hand shapes; it is not continuous ASL sentence translation, and motion-based J/Z may be less reliable.


### Analyze a local photo

Select **Upload Image** and choose JPEG, PNG, or WebP up to 8 MB. The webcam stops; the browser uses a separate MediaPipe IMAGE detector and the same classifier. The app does not upload or keep the photo. Review all three scores and pick **Add Letter** only if the result looks right. No hand, low scores, and possible motion-based J/Z results cannot be appended from a photo. Choose **Webcam** to return to live recognition. Signer-disjoint testing still requires consented, signer-labeled images or recordings not included here.

### Evaluate on unseen signers

For a consented landmark CSV containing label, 63 feature values, and a pseudonymous signer_id for every selected row, run `python training/train_model.py --csv_path dataset/landmarks.csv --signer-disjoint`. This mode ignores unannotated image directories and keeps each person entirely in one of training, early-stopping validation, or test. The metrics JSON reports aggregate signer counts but never signer IDs. Keep signer identifiers and raw photos private. The old sample-stratified mode is not an unseen-signer benchmark. No new model accuracy is claimed.

### Browser production checklist

Use HTTPS or localhost for the camera. The Stop camera control releases media
tracks; the same happens on a hidden tab or when switching to an image. Denied
or disconnected cameras can be retried without uploading a photo. Photos are
checked for JPEG, PNG, or still WebP format, at most 8 MB encoded, 16 megapixels,
and 8192 pixels per edge before the decoder is invoked. The temporary object
URL is revoked and image processing never sends photo bytes to a server. The
model and MediaPipe dependencies still require the network on a first load.

Before labeling the model release-ready: run the signer-disjoint benchmark
on consented A–Z data and publish per-letter results and test signer count;
test the browser with real cameras and permission-denial/recovery on current
Android, iOS and desktop. Do not present static-letter scores as verification
of motion letters or claim continuous ASL translation. These device and
real-data release checks are not represented by mocked CI.

`python training/check_release_report.py <report.json> --model models/asl_model.h5 --labels models/labels.json --min-signers 5 --min-support 20 --min-f1 .85 --min-recall .70`
illustrates machine-checking a signer-disjoint report against the exact Keras model and ordered label files. Retrain to generate artifact hashes for older reports. The separately converted browser model still needs its own compatibility test. Set thresholds with
reviewers before training; these example values are not validated clinical or
accessibility standards. The gate does not authenticate the provenance or consent
of its input and does not verify continuous signing or device compatibility.
