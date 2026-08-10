"""Technical quality pass over a video: blur, exposure, motion. Pure OpenCV, no models."""
import sys, time, cv2, numpy as np

path = sys.argv[1]
sample_fps = float(sys.argv[2]) if len(sys.argv) > 2 else 1.0

cap = cv2.VideoCapture(path)
src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
step = max(1, int(round(src_fps / sample_fps)))

t0 = time.time()
rows, prev = [], None
idx = 0
while True:
    ok = cap.grab()
    if not ok:
        break
    if idx % step == 0:
        ok, frame = cap.retrieve()
        if not ok:
            break
        g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(g, (320, 180))
        blur = cv2.Laplacian(small, cv2.CV_64F).var()
        mean, std = float(small.mean()), float(small.std())
        clipped = float(((small < 8) | (small > 247)).mean())
        motion = float(np.abs(small.astype(np.int16) - prev).mean()) if prev is not None else 0.0
        prev = small.astype(np.int16)
        rows.append((idx / src_fps, blur, mean, std, clipped, motion))
    idx += 1
cap.release()
el = time.time() - t0
dur = total / src_fps if total else idx / src_fps

print(f"frames_decoded={idx} sampled={len(rows)} src_fps={src_fps:.1f} dur={dur:.1f}s")
print(f"wall={el:.2f}s  RTF={dur/el:.1f}x realtime  ({idx/el:.0f} fps decode)")
a = np.array([r[1:] for r in rows])
names = ["blur(lapvar)", "brightness", "contrast(std)", "clipped_px", "motion"]
for i, n in enumerate(names):
    c = a[:, i]
    print(f"  {n:15} min={c.min():8.2f} p50={np.median(c):8.2f} max={c.max():8.2f}")
sharp = a[:, 0]
thr = np.percentile(sharp, 25)
print(f"  -> {int((sharp < thr).sum())}/{len(sharp)} sampled frames below p25 sharpness ({thr:.1f}) = soft/blurry candidates")
