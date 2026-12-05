"""Independent check of the IMU A stabilisation with an AprilTag fixed in the room.

The stabilisation results so far compute the camera orientation from IMU A and the motor encoders
through the kinematics, so they cannot show an error in those. Here the camera itself measures:
a tag fixed in the room moves in the image when, and only when, the camera rotates (and a little
when it translates: put the tag far away).

No camera intrinsics are needed. Two runs from the web page (section "IMU 穩定"), each writes a
stab/ref CSV and a tags CSV with the same time stamp:

1. Reference run ("對照組" ticked): all joints held, so camera = base. The base rotation from IMU A
   is integrated and a 3x3 map M from the camera rotation (small-angle rotation vector, camera
   start axes) to the tag image features [Δcx px, Δcy px, Δangle deg] is fitted. Its fit quality
   also checks the IMU A integration and the frame rotations. Turn, tilt forward/back and tilt
   sideways the base in this run so all three columns of M are seen.
2. Stabilisation run: the camera rotation is measured from the tag, r_tag = M⁻¹ Δfeatures, and
   compared with the base rotation (from IMU A) and with the IMU A + encoder estimate.

    python tag_check.py ref_MMDD_HHMMSS.csv tags_<ref>.csv stab_MMDD_HHMMSS.csv tags_<stab>.csv

Prints per axis (camera x forward / y left / z up at the start pose) the rms rotation of base,
camera from the tag and camera from IMU + encoders, and the reduction measured by the tag.
"""
import argparse
import os
import sys

import numpy as np
from scipy.spatial.transform import Rotation as Rot

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import imu_a  # noqa: E402,F401  (makes gimbal_control importable)
from gimbal_control.kinematics import GimbalKinematics  # noqa: E402

AXES = ('x (roll)', 'y (pitch)', 'z (yaw)')
LAGS_MS = range(-40, 161, 10)     # camera frame time stamp minus true exposure time, searched


def load_imu(path):
    d = np.genfromtxt(path, delimiter=',', names=True)
    if 'tm' not in d.dtype.names:
        raise SystemExit(f'{path}: no tm column (written by an older imu_stab.py)')
    tm = d['tm']
    w = np.radians(np.nan_to_num(np.vstack([d['wx'], d['wy'], d['wz']]).T))
    q = np.radians(np.vstack([d['meas_yaw'], d['meas_pitch'], d['meas_roll']]).T)
    kin = GimbalKinematics('yaw_roll_pitch')
    R = [Rot.identity()]
    for j in range(1, len(tm)):                       # base orientation, body rates in G
        R.append(R[-1] * Rot.from_rotvec(w[j] * (tm[j] - tm[j - 1])))
    R_WG = Rot.concatenate(R)
    R_GC = Rot.from_matrix(np.array([kin.R_BC(qq) for qq in q]))
    return tm, R_WG, R_WG * R_GC


def load_tags(path):
    d = np.genfromtxt(path, delimiter=',', names=True)
    d = d[~np.isnan(d['id'])]
    if len(d) < 10:
        raise SystemExit(f'{path}: tag seen in only {len(d)} frames')
    if len(set(d['id'].astype(int))) > 1:
        raise SystemExit(f'{path}: more than one tag id; keep only one tag in view')
    P = np.stack([np.vstack([d[f'x{k}'], d[f'y{k}']]).T for k in range(4)], axis=1)   # n x 4 x 2
    c = P.mean(axis=1)
    edges = np.roll(P, -1, axis=1) - P
    ang = np.arctan2(edges[..., 1], edges[..., 0])
    ang = ang - np.arange(4) * np.pi / 2                       # all four edges -> same angle
    ang = np.degrees(np.angle(np.exp(1j * ang).mean(axis=1)))   # circular mean
    f = np.column_stack([c[:, 0], c[:, 1], np.unwrap(ang, period=360)])
    return d['tm'], f


def rotvec_at(tm, R, t, R0):
    """Rotation vector (deg) of R0⁻¹ R(t), i.e. relative to R0 in R0's axes; R interpolated."""
    t = np.clip(t, tm[0], tm[-1])
    j = np.clip(np.searchsorted(tm, t), 1, len(tm) - 1)
    a = (t - tm[j - 1]) / (tm[j] - tm[j - 1])
    out = []
    for jj, aa in zip(j, a):
        dr = (R[jj - 1].inv() * R[jj]).as_rotvec()
        out.append((R0.inv() * R[jj - 1] * Rot.from_rotvec(aa * dr)).as_rotvec())
    return np.degrees(np.array(out))


def inside(t_tag, tm, lag):
    return (t_tag - lag >= tm[0]) & (t_tag - lag <= tm[-1])


def fit_map(tm, R_WC, t_tag, f):
    """Least-squares f ≈ M r + b over the lag search; returns M, b, lag, rms residual, R²."""
    best = None
    for lag_ms in LAGS_MS:
        lag = lag_ms / 1000.0
        ok = inside(t_tag, tm, lag)
        r = rotvec_at(tm, R_WC, t_tag[ok] - lag, R_WC[0])
        A = np.column_stack([r, np.ones(len(r))])
        X, *_ = np.linalg.lstsq(A, f[ok], rcond=None)
        res = f[ok] - A @ X
        score = np.sum(res ** 2 / f[ok].var(axis=0))
        if best is None or score < best[0]:
            r2 = 1 - res.var(axis=0) / f[ok].var(axis=0)
            best = (score, X[:3].T, X[3], lag, np.sqrt((res ** 2).mean(axis=0)), r2, r.std(axis=0))
    return best[1:]


def rms(x):
    return np.sqrt(np.mean(np.asarray(x) ** 2, axis=0))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('ref_csv')
    p.add_argument('ref_tags')
    p.add_argument('stab_csv')
    p.add_argument('stab_tags')
    a = p.parse_args()

    tm, _, R_WC = load_imu(a.ref_csv)
    t_tag, f = load_tags(a.ref_tags)
    M, b, lag, res, r2, spread = fit_map(tm, R_WC, t_tag, f)
    print(f'reference run: {len(t_tag)} tag frames, camera rotation spread (std) '
          + ', '.join(f'{n} {s:.1f}°' for n, s in zip(AXES, spread)))
    print(f'  camera time lag {lag * 1000:.0f} ms; fit residual cx {res[0]:.1f} px, cy {res[1]:.1f} px, '
          f'angle {res[2]:.2f}°; R² {r2[0]:.3f} / {r2[1]:.3f} / {r2[2]:.3f}')
    print('  M (rows cx px, cy px, angle °; columns camera rotation about x, y, z in °):')
    for row in M:
        print('   ' + ' '.join(f'{v:8.2f}' for v in row))
    if min(spread) < 2.0:
        print('  WARNING: the reference run hardly rotated about one axis; M is poorly determined there')
    print(f'  condition number of M: {np.linalg.cond(M):.1f}')

    tm, R_WG, R_WC = load_imu(a.stab_csv)
    t_tag, f = load_tags(a.stab_tags)
    ok = inside(t_tag, tm, lag)
    t = t_tag[ok] - lag
    r_tag = np.linalg.solve(M, (f[ok] - f[ok][0]).T).T            # camera from the tag
    r_est = rotvec_at(tm, R_WC, t, R_WC[0])                       # camera from IMU A + encoders
    R0 = R_WG[0] * (R_WG[0].inv() * R_WC[0])                      # base, in the camera start axes
    r_base = rotvec_at(tm, Rot.concatenate([R * (R_WG[0].inv() * R_WC[0]) for R in R_WG]), t, R0)
    r_est -= r_est[0]
    r_base -= r_base[0]
    print(f'\nstabilisation run: {ok.sum()} tag frames over {t[-1] - t[0]:.1f} s')
    print(f'  {"axis":10s} {"base":>8s} {"cam (tag)":>10s} {"cam (IMU+enc)":>14s} {"tag - est":>10s}  reduction (tag)')
    for i, n in enumerate(AXES):
        rb, rt, re = rms(r_base[:, i]), rms(r_tag[:, i]), rms(r_est[:, i])
        print(f'  {n:10s} {rb:7.2f}° {rt:9.2f}° {re:13.2f}° {rms(r_tag[:, i] - r_est[:, i]):9.2f}°  '
              f'{100 * (1 - rt / rb):5.0f} %' if rb > 0.5 else f'  {n:10s} {rb:7.2f}°  (base hardly moved)')
    nb, nt, ne = (np.linalg.norm(x, axis=1) for x in (r_base, r_tag, r_est))
    print(f'  {"3-D angle":10s} {rms(nb):7.2f}° {rms(nt):9.2f}° {rms(ne):13.2f}° '
          f'{rms(np.linalg.norm(r_tag - r_est, axis=1)):9.2f}°  {100 * (1 - rms(nt) / rms(nb)):5.0f} %')
    print(f'  camera at the end (tag): {nt[-1]:.2f}°   max during the run: {nt.max():.2f}°')


if __name__ == '__main__':
    main()
