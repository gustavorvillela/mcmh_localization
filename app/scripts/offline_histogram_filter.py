#!/usr/bin/env python3
"""Offline 2D (x, y) histogram filter / scan-likelihood maps over a recorded bag.

The heading is not estimated: at every step it is the ground-truth yaw
(/gazebo/model_states, in the map frame), so everything is a position grid.
Everything is written to a new bag, stamped with the scan times, to be played
next to the original (play_bag.launch hist_filter:=true does this):

    rosbag play --clock bags/house.bag bags/hf_house.bag

Topics:
  /hf_likelihood        PointCloud2: the CURRENT scan's likelihood alone (no history),
                        one point per free cell. Fields: "intensity" = the log value
                        scaled to 0..1 within each frame's min..max (RViz Intensity
                        transformer, e.g. rainbow, bounds 0..1), and "rgb" = the same
                        value coloured with --cmap (RViz RGB8 transformer). Show it as
                        Flat Squares of the cell size.
                        This is the weight a particle appearing there (AMCL random
                        injection, 3MCL MH proposal) gets from this scan.
  /hf_likelihood_peaks  MarkerArray: its peaks, i.e. the places this scan cannot tell
                        apart, labelled with their mass (softmax(gain * scores), like
                        the PF weights) and the per-beam log-ratio to the best one
  /hf_belief            PointCloud2: recursive Bayes belief, same format (skipped with
                        --likelihood-only)
  /hf_peaks             MarkerArray: its peaks, labelled like the likelihood ones

--lik-theta picks the heading(s) of the likelihood map:
  mean (default)  average likelihood over --nth headings, log(mean_theta exp(score)):
                  the expected weight of a particle there with a random heading
                  (e.g. AMCL random injections). Soft, round blobs.
  max             best heading per cell: places matching the scan at ANY heading.
  gt              the GT yaw only: sharp, cross-shaped ridges along the walls.

Belief prediction: the odom displacement, rotated into the map with the GT yaw,
shifts the grid; a Gaussian blur (alpha3/alpha4 from the params file) adds
motion noise. Correction: the localizer's likelihood-field model
(parallel_utils.compute_likelihoods), computed for all cells at once by
grid_loglik (identical results for poses at cell centres). Scores are per-beam
MEAN log-likelihoods (tempered); scale them with --gain.
"""
import argparse
import math
import os
import sys

import numpy as np
import rosbag
import rospy
import yaml
from geometry_msgs.msg import Point
from matplotlib import colormaps
from sensor_msgs.msg import PointCloud2, PointField
from numba import njit, prange
from scipy.ndimage import distance_transform_edt, gaussian_filter, maximum_filter, shift
from scipy.signal import fftconvolve
from scipy.special import logsumexp
from std_msgs.msg import ColorRGBA, Header
from visualization_msgs.msg import Marker, MarkerArray

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from gt_offset import detect_map_origin, find_robot_index, world_to_map  # noqa: E402

PKG_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ROBOT_RADIUS = 0.18  # same body check as compute_likelihoods
CLOUD_Z = 0.02  # heatmap height: above the map, so RViz never blends them in random order
CLOUD_FIELDS = [PointField("x", 0, PointField.FLOAT32, 1), PointField("y", 4, PointField.FLOAT32, 1),
                PointField("z", 8, PointField.FLOAT32, 1), PointField("rgb", 12, PointField.FLOAT32, 1),
                PointField("intensity", 16, PointField.FLOAT32, 1)]
CMAP_RGB = None  # 256 packed 0x00RRGGBB colours, set from --cmap in main()


def packed_cmap(name):
    c = (colormaps[name](np.linspace(0.0, 1.0, 256))[:, :3] * 255).astype(np.uint32)
    return (c[:, 0] << 16) | (c[:, 1] << 8) | c[:, 2]


def yaw_of(q):
    return math.atan2(2.0 * (q.w * q.z + q.x * q.y), 1.0 - 2.0 * (q.y * q.y + q.z * q.z))


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def interp_angle(t, ts, angles_unwrapped):
    return float(wrap(np.interp(t, ts, angles_unwrapped)))


@njit(cache=True, parallel=True)
def grid_loglik(F, rows, cols, k, thetas, ranges, angles, step, max_range,
                laser_x, laser_y, laser_yaw, mres, rand_logp):
    """Per-beam mean log-likelihood for poses at belief-cell centres.

    Same model as parallel_utils.compute_likelihoods: F is the per-map-cell
    log(z_hit * N(dist; sigma_hit) + z_rand / max_range). A pose at the centre
    of belief cell (row, col) has its beam endpoint in map cell
    (row*k + floor(k/2 + oy/mres), col*k + floor(k/2 + ox/mres)), so for a
    given heading every beam is one integer offset, shared by all cells.
    Returns (len(thetas), len(rows)) float32."""
    H, W = F.shape
    nt = thetas.shape[0]
    n = rows.shape[0]
    beams = np.arange(0, ranges.shape[0], step)
    nb = beams.shape[0]
    out = np.empty((nt, n), dtype=np.float32)
    dr = np.empty(nb, dtype=np.int64)
    dc = np.empty(nb, dtype=np.int64)
    ok = np.empty(nb, dtype=np.bool_)
    half = k / 2.0
    for t in range(nt):
        c, s = math.cos(thetas[t]), math.sin(thetas[t])
        sx = c * laser_x - s * laser_y
        sy = s * laser_x + c * laser_y
        n_bad = 0
        for b in range(nb):
            r = ranges[beams[b]]
            if not np.isfinite(r) or r >= max_range or r <= 0:
                ok[b] = False
                n_bad += 1
                continue
            a = thetas[t] + laser_yaw + angles[beams[b]]
            dc[b] = int(math.floor(half + (sx + r * math.cos(a)) / mres))
            dr[b] = int(math.floor(half + (sy + r * math.sin(a)) / mres))
            ok[b] = True
        for i in prange(n):
            acc = n_bad * rand_logp
            R = rows[i] * k
            C = cols[i] * k
            for b in range(nb):
                if ok[b]:
                    rr = R + dr[b]
                    cc = C + dc[b]
                    if 0 <= rr < H and 0 <= cc < W:
                        acc += F[rr, cc]
                    else:
                        acc += rand_logp
            out[t, i] = acc / nb
    return out


def read_inputs(bag_path, scan_topic, odom_topic, robot_name):
    """Map, GT yaw track (map frame), odom track and scans from the bag."""
    map_msg = None
    gt_t, gt_yaw = [], []
    od_t, od = [], []
    scans = []
    origin = None
    with rosbag.Bag(bag_path) as bag:
        topics = ["/map", "/gazebo/model_states", odom_topic, scan_topic]
        total = bag.get_message_count(topics)
        for k, (topic, msg, t) in enumerate(bag.read_messages(topics=topics)):
            if k % 20000 == 0:
                print(f"\r[read] {k}/{total} messages", end="", flush=True)
            ts = t.to_sec()
            if topic == "/map":
                map_msg = msg
            elif topic == "/gazebo/model_states":
                if origin is None:
                    world, origin = detect_map_origin(msg.name)
                    if origin is None:
                        print("\n[warn] unknown world, assuming map == Gazebo world")
                        origin = (0.0, 0.0, 0.0)
                    else:
                        print(f"\n[gt] world '{world}', map origin in world: {origin}")
                i = find_robot_index(msg.name, robot_name)
                if i is None:
                    continue
                p = msg.pose[i]
                _, _, yaw = world_to_map(p.position.x, p.position.y, yaw_of(p.orientation), origin)
                gt_t.append(ts)
                gt_yaw.append(yaw)
            elif topic == odom_topic:
                p = msg.pose.pose
                od_t.append(ts)
                od.append((p.position.x, p.position.y, yaw_of(p.orientation)))
            else:
                scans.append((t, msg))
    print()
    if map_msg is None:
        sys.exit("no /map message in the bag")
    if not gt_t:
        sys.exit("no ground truth (/gazebo/model_states) for the robot in the bag")
    od = np.array(od, dtype=np.float64)
    return (map_msg,
            np.array(gt_t), np.unwrap(np.array(gt_yaw)),
            np.array(od_t), od[:, 0], od[:, 1], np.unwrap(od[:, 2]),
            scans)


def heatmap(lv, cell_x, cell_y, header, range_nats):
    """Log-values of the valid cells -> PointCloud2 (rgb from --cmap + 0..1 intensity), one point per cell.

    Colours span each frame's own min..max (range_nats <= 0), or the top
    range_nats below its max; cells under that range are left out (transparent)."""
    span = range_nats if range_nats > 0 else max(lv.max() - lv.min(), 1e-9)
    v = np.clip((lv - lv.max() + span) / span, 0.0, 1.0)
    keep = v > 0 if range_nats > 0 else np.ones(len(v), dtype=bool)
    n = int(keep.sum())
    pts = np.empty(n, dtype=[("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("rgb", "<u4"), ("intensity", "<f4")])
    pts["x"], pts["y"], pts["z"] = cell_x[keep], cell_y[keep], CLOUD_Z
    pts["rgb"] = CMAP_RGB[np.round(v[keep] * 255).astype(int)]
    pts["intensity"] = v[keep]
    return PointCloud2(header=header, height=1, width=n, fields=CLOUD_FIELDS, is_bigendian=False,
                       point_step=20, row_step=20 * n, data=pts.tobytes(), is_dense=True)


def find_peaks(lv, vy, vx, shape, disk, peak_nats, max_peaks):
    """Local maxima of a log-distribution over the valid cells.

    Returns [(row, col, mass, dlog)], biggest mass first: mass = probability
    within the disk around the peak, dlog = log-value minus the top peak's."""
    logp = np.full(shape, -np.inf)
    logp[vy, vx] = lv - logsumexp(lv)
    prob = np.exp(logp)
    lmax = maximum_filter(logp, footprint=disk, mode="constant", cval=-np.inf)
    top = logp.max()
    cand = np.argwhere((logp == lmax) & np.isfinite(logp) & (logp >= top - peak_nats))
    if len(cand) == 0:
        return []
    mass = np.clip(fftconvolve(prob, disk.astype(float), mode="same"), 0.0, 1.0)
    cand = sorted(cand, key=lambda rc: -mass[rc[0], rc[1]])
    r = disk.shape[0] // 2
    peaks = []
    for rr, cc in cand:  # non-maximum suppression on plateaus
        if all((rr - p[0]) ** 2 + (cc - p[1]) ** 2 > r * r for p in peaks):
            peaks.append((rr, cc, float(mass[rr, cc]), float(logp[rr, cc] - top)))
        if len(peaks) >= max_peaks:
            break
    return peaks


def peak_markers(peaks, header, ns, ox, oy, res):
    arr = MarkerArray()
    clear = Marker()
    clear.header = header
    clear.ns = ns
    clear.action = Marker.DELETEALL
    arr.markers.append(clear)
    for k, (rr, cc, mass, dlog) in enumerate(peaks):
        x, y = ox + (cc + 0.5) * res, oy + (rr + 0.5) * res
        # red = dominant, blue = negligible (by mass, log scale down to 1e-6)
        w = float(np.clip(1.0 + np.log10(max(mass, 1e-12)) / 6.0, 0.0, 1.0))
        sph = Marker()
        sph.header, sph.ns, sph.id = header, ns, 2 * k
        sph.type, sph.action = Marker.SPHERE, Marker.ADD
        sph.pose.position = Point(x, y, 0.1)
        sph.pose.orientation.w = 1.0
        d = 0.12 + 0.5 * math.sqrt(mass)
        sph.scale.x = sph.scale.y = sph.scale.z = d
        sph.color = ColorRGBA(w, 0.2, 1.0 - w, 0.8)
        txt = Marker()
        txt.header, txt.ns, txt.id = header, ns, 2 * k + 1
        txt.type, txt.action = Marker.TEXT_VIEW_FACING, Marker.ADD
        txt.pose.position = Point(x, y, 0.45)
        txt.pose.orientation.w = 1.0
        txt.scale.z = 0.25
        txt.color = ColorRGBA(1.0, 1.0, 1.0, 1.0)
        m = f"{100 * mass:.1f}%" if mass >= 1e-3 else f"{mass:.0e}"
        txt.text = f"#{k + 1} {m}" + (f" ({dlog:+.1f})" if k else "")
        arr.markers += [sph, txt]
    return arr


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("bag", help="bag name in bags/ (e.g. house) or a path to a .bag")
    ap.add_argument("--out", help="output bag (default: bags/hf_<name>.bag)")
    ap.add_argument("--params", default="amhmcl", help="params yaml name in params/ or path")
    ap.add_argument("--res", type=float, default=None,
                    help="belief cell size [m], a multiple of the map res (default: the map res). Keep it "
                         "<= sigma_hit: coarser cells sample the narrow likelihood peak badly")
    ap.add_argument("--likelihood-only", action="store_true",
                    help="only the per-scan likelihood topics, no belief (no history)")
    ap.add_argument("--lik-theta", choices=("mean", "max", "gt"), default="mean",
                    help="likelihood over --nth headings averaged (mean) or best (max), or at the GT yaw only")
    ap.add_argument("--nth", type=int, default=72, help="headings for --lik-theta mean/max (72 = 5 deg)")
    ap.add_argument("--every", type=int, default=1, help="update on every n-th scan")
    ap.add_argument("--gain", type=float, default=1.0, help="multiplier on the per-beam mean log-likelihood")
    ap.add_argument("--sigma-min", type=float, default=0.05, help="minimum xy motion blur per update [m]")
    ap.add_argument("--uniform-mix", type=float, default=1e-6, help="uniform mass mixed in per update")
    ap.add_argument("--range-nats", type=float, default=0.0,
                    help="log-belief range shown in the heatmap, below the peak; cells under it are transparent. "
                         "0 (default): each frame spans its full min..max, so every free cell is coloured")
    ap.add_argument("--peak-radius", type=float, default=0.5,
                    help="peaks closer than this [m] are one mode; its mass is summed within it")
    ap.add_argument("--peak-nats", type=float, default=15.0,
                    help="belief peaks shown: log-belief within this of the top peak")
    ap.add_argument("--lik-peak-nats", type=float, default=1.0,
                    help="likelihood peaks shown: gain * per-beam mean score within this of the best")
    ap.add_argument("--max-peaks", type=int, default=8)
    ap.add_argument("--cmap", default="turbo",
                    help="matplotlib colormap baked into the rgb field (turbo, rainbow, jet, viridis, ...)")
    ap.add_argument("--topic", default="/hf_belief")
    ap.add_argument("--scan-topic", default="/scan")
    ap.add_argument("--odom-topic", default="/odom")
    ap.add_argument("--robot", default="turtlebot3_waffle")
    ap.add_argument("--npz", action="store_true", help="also save the beliefs (float32) next to the out bag")
    a = ap.parse_args()
    global CMAP_RGB
    CMAP_RGB = packed_cmap(a.cmap)

    bag_path = a.bag if a.bag.endswith(".bag") else os.path.join(PKG_DIR, "bags", a.bag + ".bag")
    name = os.path.splitext(os.path.basename(bag_path))[0]
    out_path = a.out or os.path.join(os.path.dirname(bag_path), f"hf_{name}.bag")
    params_path = a.params if a.params.endswith(".yaml") else os.path.join(PKG_DIR, "params", a.params + ".yaml")
    with open(params_path) as f:
        P = yaml.safe_load(f) or {}
    sm = dict(
        sigma_hit=float(P.get("sigma_hit", 0.2)), z_hit=float(P.get("z_hit", 0.8)),
        z_rand=float(P.get("z_rand", 0.2)), max_range=float(P.get("max_range", 10.0)),
        step=int(P.get("step", 1)),
        laser_x=float(P.get("laser_x", 0.0)), laser_y=float(P.get("laser_y", 0.0)),
        laser_yaw=float(P.get("laser_yaw", 0.0)),
    )
    alpha3 = float(P.get("alpha3", 0.2))  # translation noise from translation
    alpha4 = float(P.get("alpha4", 0.2))  # translation noise from rotation

    (map_msg, gt_t, gt_yaw, od_t, od_x, od_y, od_yaw, scans) = read_inputs(
        bag_path, a.scan_topic, a.odom_topic, a.robot)

    # ---- map, distance map (as AMCMHLocalizer.load_map) and log-likelihood field
    W, H = map_msg.info.width, map_msg.info.height
    mres = map_msg.info.resolution
    ox, oy = map_msg.info.origin.position.x, map_msg.info.origin.position.y
    map_2d = np.array(map_msg.data, dtype=np.int8).reshape((H, W))
    dist_2d = distance_transform_edt(map_2d == 0) * mres
    dist_2d[map_2d == -1] = 10 * sm["max_range"]
    sig = sm["sigma_hit"]
    p_hit = np.exp(-0.5 * (dist_2d / sig) ** 2) / np.sqrt(2 * np.pi * sig ** 2)
    F = np.log(sm["z_hit"] * p_hit + sm["z_rand"] / sm["max_range"] + 1e-10)
    rand_logp = float(np.log(sm["z_rand"] / sm["max_range"] + 1e-10))

    # ---- belief grid --------------------------------------------------------
    k = max(1, int(round(a.res / mres))) if a.res else 1
    res = k * mres
    gw, gh = W // k, H // k
    ii, jj = np.meshgrid(np.arange(gw), np.arange(gh))  # (gh, gw), row = y
    mi = np.clip(((ii + 0.5) * k).astype(int), 0, W - 1)
    mj = np.clip(((jj + 0.5) * k).astype(int), 0, H - 1)
    valid = (map_2d[mj, mi] == 0) & (dist_2d[mj, mi] > ROBOT_RADIUS / 2)
    vy, vx = np.nonzero(valid)
    n_valid = len(vy)
    thetas = np.arange(a.nth) * 2 * np.pi / a.nth
    print(f"[grid] {gw}x{gh} cells of {res:.3f} m, {n_valid} free | "
          f"{'likelihood only' if a.likelihood_only else 'belief + likelihood'}, "
          f"likelihood heading: {a.lik_theta} | sensor model: {sm}")

    rc = max(1, int(round(a.peak_radius / res)))
    yy, xx = np.mgrid[-rc:rc + 1, -rc:rc + 1]
    disk = (xx * xx + yy * yy) <= rc * rc

    uniform = valid / float(n_valid)
    bel = uniform.copy()

    def loglik(th, scan):
        ranges = np.array(scan.ranges, dtype=np.float32)
        angles = np.linspace(scan.angle_min, scan.angle_max, len(ranges)).astype(np.float64)
        return grid_loglik(F, vy, vx, k, np.atleast_1d(np.asarray(th, dtype=np.float64)), ranges, angles,
                           sm["step"], sm["max_range"], sm["laser_x"], sm["laser_y"], sm["laser_yaw"],
                           mres, rand_logp).astype(np.float64)

    frame_id = map_msg.header.frame_id or "map"
    cell_x = (ox + (vx + 0.5) * res).astype(np.float32)
    cell_y = (oy + (vy + 0.5) * res).astype(np.float32)

    scans = scans[::a.every]
    prev = None  # (odom x, y, yaw, gt yaw) at the last update
    raw = []
    with rosbag.Bag(out_path, "w") as out:
        for n, (t, scan) in enumerate(scans):
            ts = t.to_sec()
            g_yaw = interp_angle(ts, gt_t, gt_yaw)
            header = Header(frame_id=frame_id)
            header.stamp = scan.header.stamp if scan.header.stamp != rospy.Time() else t

            # -- scan likelihood at every cell: GT yaw, or averaged / best over headings
            L_gt = loglik(g_yaw, scan)[0]
            if a.lik_theta == "gt":
                ll = a.gain * L_gt
            else:
                L_all = a.gain * loglik(thetas, scan)
                ll = (logsumexp(L_all, axis=0) - np.log(len(thetas)) if a.lik_theta == "mean"
                      else L_all.max(axis=0))
            out.write("/hf_likelihood", heatmap(ll, cell_x, cell_y, header, 0.0), t)
            lpk = find_peaks(ll, vy, vx, (gh, gw), disk, a.lik_peak_nats, a.max_peaks)
            out.write("/hf_likelihood_peaks", peak_markers(lpk, header, "likelihood", ox, oy, res), t)
            status = f"lik peaks: {len(lpk)}"

            if not a.likelihood_only:
                o = (np.interp(ts, od_t, od_x), np.interp(ts, od_t, od_y), interp_angle(ts, od_t, od_yaw))
                # -- predict: odom displacement in the robot frame, rotated into the map with GT yaw
                if prev is not None:
                    px, py, pyaw, pg = prev
                    dx, dy = o[0] - px, o[1] - py
                    c, s_ = math.cos(pyaw), math.sin(pyaw)
                    fx, fy = c * dx + s_ * dy, -s_ * dx + c * dy  # robot frame
                    c, s_ = math.cos(pg), math.sin(pg)
                    mx, my = c * fx - s_ * fy, s_ * fx + c * fy  # map frame
                    trans = math.hypot(dx, dy)
                    rot = abs(wrap(o[2] - pyaw))
                    bel = shift(bel, (my / res, mx / res), order=1, mode="constant", cval=0.0)
                    sigma = math.hypot(alpha3 * trans + alpha4 * rot, a.sigma_min) / res
                    bel = gaussian_filter(bel, sigma, mode="constant")
                    bel *= valid
                    tot = bel.sum()
                    bel = bel / tot if tot > 0 else uniform.copy()
                    bel = (1 - a.uniform_mix) * bel + a.uniform_mix * uniform
                prev = (o[0], o[1], o[2], g_yaw)

                # -- correct (always at the GT yaw)
                lb = np.log(bel[vy, vx] + 1e-300) + a.gain * L_gt
                lb -= logsumexp(lb)
                bel = np.zeros_like(bel)
                bel[vy, vx] = np.exp(lb)

                out.write(a.topic, heatmap(lb, cell_x, cell_y, header, a.range_nats), t)
                bpk = find_peaks(lb, vy, vx, (gh, gw), disk, a.peak_nats, a.max_peaks)
                out.write("/hf_peaks", peak_markers(bpk, header, "belief", ox, oy, res), t)
                status += f"  belief modes>=1%: {sum(p[2] >= 0.01 for p in bpk)}"
                if a.npz:
                    raw.append(bel.astype(np.float32))

            print(f"\r[{n + 1}/{len(scans)}]  t={ts:7.2f}s  {status}   ", end="", flush=True)
    print(f"\n[done] wrote {len(scans)} frames -> {out_path}")

    if a.npz and raw:
        npz_path = os.path.splitext(out_path)[0] + ".npz"
        np.savez_compressed(npz_path, belief=np.array(raw), stamps=np.array([t.to_sec() for t, _ in scans]),
                            origin=np.array([ox, oy]), resolution=res, valid=valid)
        print(f"[done] beliefs -> {npz_path}")


if __name__ == "__main__":
    main()
