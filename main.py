import os
import argparse
import numpy as np
import cv2
import matplotlib.pyplot as plt

from skimage.feature import corner_harris, peak_local_max


# ============================================================
# Step 1: Harris (USING YOUR PROVIDED CODE)
# ============================================================
def get_harris_corners(im, edge_discard=20):
    """
    im: grayscale float image in [0,1], shape (H,W)
    returns:
      h: Harris response map, shape (H,W)
      coords: 2 x N array (ys, xs)
    """
    assert edge_discard >= 20

    h = corner_harris(im, method='eps', sigma=1)
    coords = peak_local_max(h, min_distance=1)

    edge = edge_discard
    mask = (coords[:, 0] > edge) & \
           (coords[:, 0] < im.shape[0] - edge) & \
           (coords[:, 1] > edge) & \
           (coords[:, 1] < im.shape[1] - edge)

    coords = coords[mask].T  # (2,N) => (ys, xs)
    return h, coords


def dist_SSD(x, c):
    """
    Squared Euclidean distances between row-vectors in x and c.
    x: (N,D), c: (M,D)
    returns: (N,M) squared distances
    """
    ndata, dimx = x.shape
    ncenters, dimc = c.shape
    assert dimx == dimc, 'Data dimension does not match dimension of centers'

    return (np.ones((ncenters, 1)) * np.sum((x**2).T, axis=0)).T + \
           np.ones((ndata, 1)) * np.sum((c**2).T, axis=0) - \
           2 * np.inner(x, c)


# ============================================================
# Utilities
# ============================================================
def ensure_dir(p: str):
    os.makedirs(p, exist_ok=True)


def imread_color(path: str):
    img = cv2.imread(path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"Could not read image: {path}")
    return img


def to_gray_f32(bgr: np.ndarray) -> np.ndarray:
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0
    return gray


def bgr_to_rgb(img_bgr):
    return cv2.cvtColor(img_bgr, cv2.COLOR_BGR2RGB)


def side_by_side(img1_bgr, img2_bgr):
    h1, w1 = img1_bgr.shape[:2]
    h2, w2 = img2_bgr.shape[:2]
    h = max(h1, h2)

    def pad_to_h(img, h):
        hh, ww = img.shape[:2]
        if hh == h:
            return img
        pad = h - hh
        return cv2.copyMakeBorder(img, 0, pad, 0, 0, borderType=cv2.BORDER_CONSTANT, value=(0, 0, 0))

    a = pad_to_h(img1_bgr, h)
    b = pad_to_h(img2_bgr, h)
    return np.concatenate([a, b], axis=1)


def save_bgr(path, img_bgr):
    cv2.imwrite(path, img_bgr)


# ============================================================
# Step 2: Simple NMS (local maximum in a window) + TopK
# ============================================================
def nms_window(points_xy_score: np.ndarray, R: np.ndarray, window_size: int = 15, max_points: int = 250):
    """
    points_xy_score: Nx3 [x, y, score] candidates
    R: Harris response map (H,W)
    window_size: odd integer; if even, we make it odd
    max_points: keep strongest after NMS
    """
    if points_xy_score.shape[0] == 0:
        return points_xy_score

    if window_size % 2 == 0:
        window_size += 1

    R = R.astype(np.float32)
    kernel = np.ones((window_size, window_size), np.uint8)
    dil = cv2.dilate(R, kernel)

    xs = points_xy_score[:, 0].astype(np.int32)
    ys = points_xy_score[:, 1].astype(np.int32)
    scores = points_xy_score[:, 2]

    keep = []
    for x, y, s in zip(xs, ys, scores):
        if R[y, x] == dil[y, x]:
            keep.append((x, y, float(s)))

    if not keep:
        return np.zeros((0, 3), dtype=np.float32)

    keep = np.array(keep, dtype=np.float32)
    keep = keep[np.argsort(-keep[:, 2])]   # sort by score desc
    keep = keep[:max_points]
    return keep


# ============================================================
# Step 3: Descriptor (40x40 -> blur -> 8x8 -> normalize)
# ============================================================
def extract_patch(gray: np.ndarray, x: int, y: int, patch_size: int = 40):
    """
    Extract patch_size x patch_size around (x,y) using reflection padding.
    """
    r = patch_size // 2
    padded = cv2.copyMakeBorder(gray, r, r, r, r, borderType=cv2.BORDER_REFLECT101)
    x2 = x + r
    y2 = y + r
    patch = padded[y2 - r:y2 + r, x2 - r:x2 + r].copy()
    return patch


def mops_descriptor(gray: np.ndarray, x: int, y: int, patch_size: int = 40, desc_size: int = 8):
    """
    Axis-aligned descriptor:
      - take 40x40 patch
      - Gaussian blur (anti-alias)
      - downsample to 8x8
      - bias/gain normalize to zero-mean, unit-std
    """
    patch = extract_patch(gray, x, y, patch_size=patch_size)
    patch_blur = cv2.GaussianBlur(patch, (0, 0), sigmaX=1.0)
    small = cv2.resize(patch_blur, (desc_size, desc_size), interpolation=cv2.INTER_AREA)

    mu = float(np.mean(small))
    sigma = float(np.std(small))
    eps = 1e-6
    norm = (small - mu) / (sigma + eps)

    return norm.reshape(-1).astype(np.float32), small.astype(np.float32)


def compute_descriptors(gray: np.ndarray, points_xy_score: np.ndarray, patch_size=40, desc_size=8):
    """
    points_xy_score: Nx3 [x,y,score]
    returns:
      kps: Nx2 int (x,y)
      scores: N float
      descs: NxD float32
      smalls: Nx8x8 float32 (for visualization)
    """
    if points_xy_score.shape[0] == 0:
        return np.zeros((0, 2), np.int32), np.zeros((0,), np.float32), np.zeros((0, desc_size * desc_size), np.float32), np.zeros((0, desc_size, desc_size), np.float32)

    kps = points_xy_score[:, :2].astype(np.int32)
    scores = points_xy_score[:, 2].astype(np.float32)

    descs, smalls = [], []
    H, W = gray.shape
    for (x, y) in kps:
        if x < 0 or x >= W or y < 0 or y >= H:
            continue
        d, s = mops_descriptor(gray, int(x), int(y), patch_size=patch_size, desc_size=desc_size)
        descs.append(d)
        smalls.append(s)

    if len(descs) == 0:
        return np.zeros((0, 2), np.int32), np.zeros((0,), np.float32), np.zeros((0, desc_size * desc_size), np.float32), np.zeros((0, desc_size, desc_size), np.float32)

    return kps, scores, np.stack(descs, axis=0), np.stack(smalls, axis=0)


# ============================================================
# Step 4: Matching using NNDR (ratio test) with SSD distance
# ============================================================
def nndr_matches_ssd(desc1: np.ndarray, desc2: np.ndarray, ratio_thresh: float = 0.5):
    """
    For each desc in image1:
      find 1NN and 2NN in image2 using SSD
      ratio = d1/d2
      accept if ratio < ratio_thresh
    returns:
      ratios (N,), nn1_idx (N,), nn2_idx (N,), d1 (N,), d2 (N,), accepted (N,)
    """
    N = desc1.shape[0]
    if N == 0 or desc2.shape[0] < 2:
        return np.ones((N,), np.float32), -np.ones((N,), np.int32), -np.ones((N,), np.int32), np.zeros((N,), np.float32), np.zeros((N,), np.float32), np.zeros((N,), dtype=bool)

    D = dist_SSD(desc1, desc2)  # squared distances, shape (N,M)
    idx_sorted = np.argsort(D, axis=1)

    nn1 = idx_sorted[:, 0]
    nn2 = idx_sorted[:, 1]
    d1 = D[np.arange(N), nn1]
    d2 = D[np.arange(N), nn2]

    ratios = d1 / (d2 + 1e-12)
    accepted = ratios < ratio_thresh
    return ratios.astype(np.float32), nn1.astype(np.int32), nn2.astype(np.int32), d1.astype(np.float32), d2.astype(np.float32), accepted


# ============================================================
# Visualizations
# ============================================================
def draw_points(img_bgr, pts_xy, color=(0, 0, 255), radius=2):
    out = img_bgr.copy()
    for (x, y) in pts_xy:
        cv2.circle(out, (int(x), int(y)), radius, color, -1, lineType=cv2.LINE_AA)
    return out


def plot_nndr_hist(out_path, ratios, thresh):
    plt.figure()
    plt.hist(ratios, bins=60)
    plt.axvline(thresh, linestyle='--', linewidth=2)
    plt.title("NNDR Distribution (SSD)")
    plt.xlabel("NNDR (d1/d2)")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def save_top5_triplets(out_path, smalls1, smalls2, nn1, nn2, ratios, accepted, topk=5):
    """
    Create a figure showing top matches by smallest ratio:
    each row = [img1 patch, img2 1NN patch, img2 2NN patch]
    """
    idx = np.where(accepted)[0]
    if idx.size == 0:
        # make a simple placeholder
        plt.figure(figsize=(8, 2))
        plt.text(0.1, 0.5, "No accepted matches at this threshold.", fontsize=14)
        plt.axis("off")
        plt.tight_layout()
        plt.savefig(out_path, dpi=200)
        plt.close()
        return

    idx = idx[np.argsort(ratios[idx])]  # best ratios first
    idx = idx[:topk]

    rows = len(idx)
    plt.figure(figsize=(9, 3 * rows))

    for r, i in enumerate(idx):
        p1 = smalls1[i]
        p2a = smalls2[nn1[i]]
        p2b = smalls2[nn2[i]]

        # upscale for nicer view
        def up(p):
            return cv2.resize(p, (80, 80), interpolation=cv2.INTER_NEAREST)

        for c, patch in enumerate([p1, p2a, p2b]):
            ax = plt.subplot(rows, 3, r * 3 + c + 1)
            ax.imshow(up(patch), cmap='gray')
            ax.axis("off")

            if c == 0:
                ax.set_title(f"Img1 feat (NNDR={ratios[i]:.3f})")
            elif c == 1:
                ax.set_title("Img2 1NN")
            else:
                ax.set_title("Img2 2NN")

    plt.suptitle("Top Matches by NNDR (SSD)", y=0.995)
    plt.tight_layout()
    plt.savefig(out_path, dpi=200)
    plt.close()


def draw_matches_lines(img1_bgr, img2_bgr, kps1, kps2, nn1, accepted, max_draw=300):
    """
    Option 2:
      - green lines between matched points (accepted)
      - red dots for unmatched points
    """
    canvas = side_by_side(img1_bgr, img2_bgr)
    h1, w1 = img1_bgr.shape[:2]

    # accepted indices
    acc_idx = np.where(accepted)[0]
    if acc_idx.size > max_draw:
        acc_idx = acc_idx[:max_draw]

    # Draw accepted matches as green lines
    for i in acc_idx:
        x1, y1 = kps1[i]
        j = nn1[i]
        x2, y2 = kps2[j]
        pt1 = (int(x1), int(y1))
        pt2 = (int(x2 + w1), int(y2))
        cv2.line(canvas, pt1, pt2, (0, 255, 0), 1, lineType=cv2.LINE_AA)

    # Unmatched = those not accepted in img1, plus those in img2 not hit by any accepted match
    unmatched1 = np.where(~accepted)[0]
    hit2 = set(nn1[accepted].tolist()) if accepted.size > 0 else set()
    all2 = set(range(kps2.shape[0]))
    unmatched2 = np.array(sorted(list(all2 - hit2)), dtype=np.int32)

    # Red dots
    for i in unmatched1[:2000]:
        x1, y1 = kps1[i]
        cv2.circle(canvas, (int(x1), int(y1)), 2, (0, 0, 255), -1, lineType=cv2.LINE_AA)

    for j in unmatched2[:2000]:
        x2, y2 = kps2[j]
        cv2.circle(canvas, (int(x2 + w1), int(y2)), 2, (0, 0, 255), -1, lineType=cv2.LINE_AA)

    return canvas


def draw_matches_colorcoded(img1_bgr, img2_bgr, kps1, kps2, nn1, accepted, max_draw=200):
    """
    Option 1:
      - color-coded matched points across both images
      - show match index number near each point
    """
    rng = np.random.default_rng(0)

    canvas = side_by_side(img1_bgr, img2_bgr)
    h1, w1 = img1_bgr.shape[:2]

    acc_idx = np.where(accepted)[0]
    if acc_idx.size > max_draw:
        acc_idx = acc_idx[:max_draw]

    for idx_num, i in enumerate(acc_idx):
        color = tuple(int(x) for x in rng.integers(0, 256, size=3))  # BGR-ish
        x1, y1 = kps1[i]
        j = nn1[i]
        x2, y2 = kps2[j]

        p1 = (int(x1), int(y1))
        p2 = (int(x2 + w1), int(y2))

        cv2.circle(canvas, p1, 4, color, -1, lineType=cv2.LINE_AA)
        cv2.circle(canvas, p2, 4, color, -1, lineType=cv2.LINE_AA)

        cv2.putText(canvas, str(idx_num), (p1[0] + 4, p1[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)
        cv2.putText(canvas, str(idx_num), (p2[0] + 4, p2[1] - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, color, 1, cv2.LINE_AA)

    return canvas


def write_html_gallery(out_dir, entries):
    """
    entries: list of (filename, caption)
    """
    html = [
        "<!DOCTYPE html>",
        "<html><head><meta charset='utf-8'><title>Feature Matching Results</title>",
        "<style>body{font-family:Arial;margin:20px} .item{margin-bottom:30px} img{max-width:100%;border:1px solid #ccc}</style>",
        "</head><body>",
        "<h1>Automatic Feature Matching Pipeline</h1>"
    ]
    for fn, cap in entries:
        html.append("<div class='item'>")
        html.append(f"<h3>{cap}</h3>")
        html.append(f"<img src='{fn}' />")
        html.append("</div>")
    html.append("</body></html>")

    with open(os.path.join(out_dir, "index.html"), "w", encoding="utf-8") as f:
        f.write("\n".join(html))


# ============================================================
# Main pipeline
# ============================================================
def run_pipeline(img1_path, img2_path, out_dir,
                 nms_window_size=15, topk=250,
                 ratio_thresh=0.5,
                 patch_size=40, desc_size=8,
                 edge_discard=20):
    ensure_dir(out_dir)

    img1 = imread_color(img1_path)
    img2 = imread_color(img2_path)

    gray1 = to_gray_f32(img1)
    gray2 = to_gray_f32(img2)

    # --- Original side-by-side
    orig_pair = side_by_side(img1, img2)
    save_bgr(os.path.join(out_dir, "01_original_pair.png"), orig_pair)

    # --- Step 1: Harris corners (your code)
    h1, coords1 = get_harris_corners(gray1, edge_discard=edge_discard)
    h2, coords2 = get_harris_corners(gray2, edge_discard=edge_discard)

    # Convert coords (ys,xs) to Nx3 [x,y,score]
    ys1, xs1 = coords1[0, :], coords1[1, :]
    ys2, xs2 = coords2[0, :], coords2[1, :]

    scores1 = h1[ys1, xs1]
    scores2 = h2[ys2, xs2]

    pts1 = np.stack([xs1, ys1, scores1], axis=1).astype(np.float32)
    pts2 = np.stack([xs2, ys2, scores2], axis=1).astype(np.float32)

    # Visualize Harris points
    img1_harris = draw_points(img1, pts1[:, :2], color=(0, 0, 255), radius=1)
    img2_harris = draw_points(img2, pts2[:, :2], color=(0, 0, 255), radius=1)
    save_bgr(os.path.join(out_dir, "02_harris_corners_pair.png"), side_by_side(img1_harris, img2_harris))

    # --- Step 2: NMS (simple window) + keep topK
    pts1_nms = nms_window(pts1, h1.astype(np.float32), window_size=nms_window_size, max_points=topk)
    pts2_nms = nms_window(pts2, h2.astype(np.float32), window_size=nms_window_size, max_points=topk)

    img1_nms = draw_points(img1, pts1_nms[:, :2], color=(0, 0, 255), radius=2)
    img2_nms = draw_points(img2, pts2_nms[:, :2], color=(0, 0, 255), radius=2)
    save_bgr(os.path.join(out_dir, "03_nms_topk_pair.png"), side_by_side(img1_nms, img2_nms))

    # --- Step 3: Descriptors
    kps1, sc1, desc1, smalls1 = compute_descriptors(gray1, pts1_nms, patch_size=patch_size, desc_size=desc_size)
    kps2, sc2, desc2, smalls2 = compute_descriptors(gray2, pts2_nms, patch_size=patch_size, desc_size=desc_size)

    if desc1.shape[0] == 0 or desc2.shape[0] < 2:
        print("Not enough descriptors to match. Try lowering edge_discard or increasing topk.")
        return

    # --- Step 4: Matching with NNDR (SSD)
    ratios, nn1, nn2, d1, d2, accepted = nndr_matches_ssd(desc1, desc2, ratio_thresh=ratio_thresh)

    # Histogram
    plot_nndr_hist(os.path.join(out_dir, "04_nndr_hist.png"), ratios, ratio_thresh)

    # Top-5 match triplets
    save_top5_triplets(os.path.join(out_dir, "05_top5_triplets.png"),
                       smalls1, smalls2, nn1, nn2, ratios, accepted, topk=5)

    # Match viz (Option 2: lines + unmatched)
    matches_lines = draw_matches_lines(img1, img2, kps1, kps2, nn1, accepted, max_draw=300)
    save_bgr(os.path.join(out_dir, "06_matches_lines.png"), matches_lines)

    # Match viz (Option 1: color-coded + indices)
    matches_color = draw_matches_colorcoded(img1, img2, kps1, kps2, nn1, accepted, max_draw=200)
    save_bgr(os.path.join(out_dir, "07_matches_colorcoded.png"), matches_color)

    # Simple stats print
    matched = int(np.sum(accepted))
    total = int(kps1.shape[0])
    print(f"[Done] Img1 features: {total} | Matched (accepted): {matched} | Unmatched: {total - matched}")
    print(f"NMS window size: {nms_window_size}, TopK: {topk}, NNDR threshold: {ratio_thresh}")
    print("Similarity metric: SSD (squared Euclidean distance on normalized 8x8 descriptors)")

    # HTML gallery
    entries = [
        ("01_original_pair.png", "Original Images (side-by-side)"),
        ("02_harris_corners_pair.png", f"Harris Corners (raw peaks)"),
        ("03_nms_topk_pair.png", f"After NMS + TopK (window={nms_window_size}, K={topk})"),
        ("04_nndr_hist.png", f"NNDR Histogram (SSD) with threshold = {ratio_thresh}"),
        ("05_top5_triplets.png", "Top-5 Best Matches by NNDR (Img1 patch, Img2 1NN, Img2 2NN)"),
        ("06_matches_lines.png", "Matches Visualization (Option 2: lines + unmatched red dots)"),
        ("07_matches_colorcoded.png", "Matches Visualization (Option 1: color-coded matches + indices)"),
    ]
    write_html_gallery(out_dir, entries)


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--img1", type=str, required=True, help="Path to image 1")
    ap.add_argument("--img2", type=str, required=True, help="Path to image 2")
    ap.add_argument("--out", type=str, default="outputs", help="Output directory")

    ap.add_argument("--nms_window", type=int, default=15, help="NMS window size (odd recommended)")
    ap.add_argument("--topk", type=int, default=250, help="Number of corners to keep after NMS")
    ap.add_argument("--ratio", type=float, default=0.5, help="NNDR ratio threshold (e.g., 0.5)")
    ap.add_argument("--patch_size", type=int, default=40, help="Patch size around corner")
    ap.add_argument("--desc_size", type=int, default=8, help="Downsampled descriptor size (8x8)")
    ap.add_argument("--edge_discard", type=int, default=20, help="Discard Harris corners near border")

    return ap.parse_args()


if __name__ == "__main__":
    args = parse_args()
    ensure_dir(args.out)

    run_pipeline(
        img1_path=args.img1,
        img2_path=args.img2,
        out_dir=args.out,
        nms_window_size=args.nms_window,
        topk=args.topk,
        ratio_thresh=args.ratio,
        patch_size=args.patch_size,
        desc_size=args.desc_size,
        edge_discard=args.edge_discard
    )

    # ============================================================
    # References (include in your README/Report)
    # 1) Brown, M., Szeliski, R., Winder, S. "Multi-Image Matching using Multi-Scale Oriented Patches (MOPS)"
    # 2) Harris, C. & Stephens, M. "A Combined Corner and Edge Detector", 1988
    # 3) Lowe, D. "Distinctive Image Features from Scale-Invariant Keypoints" (ratio test idea)
    # 4) scikit-image docs: corner_harris, peak_local_max
    # ============================================================