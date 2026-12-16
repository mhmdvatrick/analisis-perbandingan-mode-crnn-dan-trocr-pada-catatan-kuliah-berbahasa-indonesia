"""Adapted from scripts/auto_segment_lines_strict.py for in-memory use."""
import cv2
import numpy as np
from PIL import Image, ImageOps

def gaussian1d(a: np.ndarray, sigma: float):
    return cv2.GaussianBlur(np.float32(a).reshape(-1,1), (1,0),
                            sigmaX=0, sigmaY=sigma)[:,0]


def strong_ink_mask(img: np.ndarray, min_contrast: int = 30):
    """Isolate dark strokes on nonuniform paper; works on originals only.

    Local grayscale background subtraction suppresses many notebook rulings,
    reverse-side ghost text and uneven illumination. The original RGB image
    (not the threshold image) is what gets saved as a crop.
    """
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = cv2.GaussianBlur(gray, (0,0), sigmaX=11, sigmaY=11)
    dark = cv2.subtract(bg, gray)
    mask = np.uint8(dark >= min_contrast) * 255
    return mask


def estimate_pitch(row_proj: np.ndarray, height: int) -> float:
    """Use autocorrelation to find notebook text-line spacing, not image height."""
    sm = gaussian1d(row_proj, 2.2)
    detrend = sm - gaussian1d(row_proj, 17)
    first = max(15, int(height / 68))
    last = min(54, max(first + 5, int(height / 11)))
    pitches = list(range(first, last + 1))
    scores = [float(np.dot(detrend[:-d], detrend[d:]) / (height-d))
              for d in pitches]
    if not scores or max(scores) <= 0:
        return max(22., height / 28.)
    return float(pitches[int(np.argmax(scores))])


def maxima(signal: np.ndarray) -> list[int]:
    # Local maxima of a smoothed 1-D projection.
    return (np.flatnonzero((signal[1:-1] > signal[:-2]) &
                           (signal[1:-1] >= signal[2:])) + 1).tolist()


def detect_row_centers(mask: np.ndarray) -> tuple[list[int],float, np.ndarray]:
    h,w = mask.shape
    xa, xb = int(.14*w), int(.90*w)
    proj = (mask[:, xa:xb] > 0).sum(axis=1).astype(np.float32)
    smooth = gaussian1d(proj, 2.2)
    pitch = estimate_pitch(proj, h)
    baseline = gaussian1d(proj, 10)
    cands = []
    for p in maxima(smooth):
        if smooth[p] < max(3.0, smooth.max() * .055):
            continue
        radius = max(6, int(pitch*.38))
        left, right = max(0,p-radius), min(h,p+radius+1)
        prominence = smooth[p] - min(float(smooth[left:p+1].min()),
                                      float(smooth[p:right].min()))
        if prominence < max(1.5, smooth.max()*.028):
            continue
        local_strength = max(0., float(smooth[p]-baseline[p]))
        score = float(smooth[p]) + 0.4*local_strength
        cands.append((p,score))

    # Nonmaximum suppression at ~70% typical pitch reduces double detections.
    chosen = []
    for p,score in sorted(cands, key=lambda pair:-pair[1]):
        if all(abs(p-q) >= int(.72*pitch) for q in chosen):
            chosen.append(p)
    return sorted(chosen),pitch,smooth


def choose_box(mask: np.ndarray, center: int, pitch: float,
               before: int|None, after: int|None, pad_x: int, pad_y: int):
    h,w = mask.shape
    # A fixed maximum height avoids engulfing whole blank paragraphs.
    top = int(round(center - .57*pitch))
    bottom = int(round(center + .58*pitch))
    if before is not None:
        top = max(top, int(round((before+center)/2)))
    if after is not None:
        bottom = min(bottom, int(round((center+after)/2)))
    top = max(0, top)
    bottom = min(h, bottom)
    # Limit pad vertically to prevent bringing the adjacent row into the crop.
    top = max(0, top-min(pad_y,2))
    bottom = min(h, bottom+min(pad_y,2))
    # Use stroke contours for horizontal limits, but retain enough margin to
    # avoid dropping small punctuation. Ignore x<3% and x>98% page shadows.
    col = (mask[top:bottom] > 0).sum(axis=0)
    good = np.flatnonzero(col >= 2)
    good = good[(good >= int(w*.03)) & (good < int(w*.98))]
    if good.size:
        left = max(0, int(good.min()) - pad_x)
        right = min(w, int(good.max()) + pad_x + 1)
    else:
        left,right = 0,w
    return [int(left),int(top),int(right),int(bottom)]


def estimate_skew_angle(img: np.ndarray) -> float:
    """Robust median slope of long notebook lines, limited to +/- 6 degrees."""
    h,w=img.shape[:2]
    gray=cv2.GaussianBlur(cv2.cvtColor(img,cv2.COLOR_BGR2GRAY),(3,3),0)
    edges=cv2.Canny(gray,30,100)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=40,
                          minLineLength=int(w*.28),maxLineGap=20)
    angles=[]
    if lines is not None and np.asarray(lines).size:
        # OpenCV may return shape (N, 1, 4), (N, 4), or (4,).
        # Always normalize to one row per line segment before unpacking.
        segments = np.asarray(lines).reshape(-1, 4)
        for x1, y1, x2, y2 in segments:
            length=float(np.hypot(x2-x1,y2-y1))
            angle=float(np.degrees(np.arctan2(y2-y1,x2-x1)))
            if (length >= w*.30 and abs(angle)<6 and
                min(y1,y2)>h*.04 and max(y1,y2)<h*.94):
                angles.extend([angle]*max(1,round(length/120)))
    return float(np.median(angles)) if len(angles)>=6 else 0.


def deskew_page(img: np.ndarray, angle: float) -> np.ndarray:
    if abs(angle)<.45: return img.copy()
    h,w=img.shape[:2]
    radians=np.deg2rad(angle)
    out_w=int(np.ceil(abs(w*np.cos(radians))+abs(h*np.sin(radians))))
    out_h=int(np.ceil(abs(h*np.cos(radians))+abs(w*np.sin(radians))))
    mat=cv2.getRotationMatrix2D((w/2,h/2),angle,1.)
    mat[0,2]+=(out_w-w)/2
    mat[1,2]+=(out_h-h)/2
    return cv2.warpAffine(img,mat,(out_w,out_h),flags=cv2.INTER_CUBIC,
                          borderMode=cv2.BORDER_CONSTANT,borderValue=(255,255,255))



def segment(image):
    page = ImageOps.exif_transpose(image)
    page.thumbnail((1300, 1600))
    bgr = cv2.cvtColor(np.asarray(page), cv2.COLOR_RGB2BGR)
    bgr = deskew_page(bgr, estimate_skew_angle(bgr))
    mask = strong_ink_mask(bgr)
    # Suppress long horizontal rulings only for detection.
    rules = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1, max(24, mask.shape[1]//6)), np.uint8))
    mask = cv2.subtract(mask, rules)
    centers, pitch, _ = detect_row_centers(mask)
    neighbors = [None, *centers, None]
    boxes = [choose_box(mask, y, pitch, neighbors[i], neighbors[i+2], 10, 1)
             for i, y in enumerate(centers)]
    return Image.fromarray(cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)), boxes


def parse_boxes(spec, size):
    boxes = []
    w, h = size
    for line in spec.splitlines():
        if not line.strip():
            continue
        x, y, r, b = map(int, line.split())
        if not (0 <= x < r <= w and 0 <= y < b <= h) or len(boxes) >= 80:
            raise ValueError()
        boxes.append((x, y, r, b))
    return sorted(boxes, key=lambda box: (box[1], box[0]))


def preview(page, boxes):
    canvas = np.array(page)
    for i, (x, y, r, b) in enumerate(boxes, 1):
        color = (22, 81, 163) if i % 2 else (170, 64, 18)
        cv2.rectangle(canvas, (x,y), (r-1,b-1), color, 1)
        cv2.rectangle(canvas, (x,y), (x+23,y+15), color, -1)
        cv2.putText(canvas, str(i), (x+2,y+12), cv2.FONT_HERSHEY_SIMPLEX, .4, (255,255,255), 1, cv2.LINE_AA)
    return canvas


def read_page(reader, page, boxes, progress):
    results = []
    for i, box in enumerate(boxes, 1):
        progress(i, len(boxes))
        results.append(reader.read(page.crop(box)))
    flagged = [str(i) for i, result in enumerate(results, 1) if result.clipped or not result.text.strip()]
    return ('\n'.join(r.text for r in results), sum(r.seconds for r in results),
            ', '.join(flagged), sum(r.inference_ms for r in results))
