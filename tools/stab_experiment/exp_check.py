#!/usr/bin/env python3
"""Checks before a run, in ONE ROS process: /base_command, the predictor, the prediction rate, the tag.

    nice -n 19 python3 exp_check.py --model unet_m_all [--only base_command predictor rate tag]
                                    [--meta FILE] [--rate-only]

The earlier checks called the ros2 CLI about seven times (node list, param get, topic hz). Each call
starts a heavy Python process; on the gimbal Pi that overloaded the control loop and imu_node while
the launch ran (overruns, an IMU A stall, fewer predictions). This does the same in one process that
listens ~6 s; common.sh runs it at nice 19.

- base_command: >= 10 messages, and |receive time - stamp| (median) <= --max-clock-ms (chrony).
- predictor:    exactly one node /predictor, parameter model == --model. Where it runs is checked
                by common.sh (pgrep), not here.
- rate:         predictions/s on /gimbal/prediction >= --min-rate.
- tag:          image feedback: /gimbal/tag (vision node) >= --min-tag-rate frames/s with the tag in
                >= --min-tag-seen % of them, and /gimbal_control has vision_gain > 0 (--vision-gain,
                the series' value) and a tag_calibration_file. Whether the calibration loaded is in
                the launch log (common.sh).
Prints one line per check, ERROR lines for failures; exit code 1 if any failed. --meta writes the
results as YAML lines (for meta.yaml); --rate-only prints only the prediction rate (for loadtest.sh).
"""
import argparse
import sys
import time

import rclpy
from geometry_msgs.msg import TwistStamped
from gimbal_interfaces.msg import BaseMotionCandidates, TagObservation
from rcl_interfaces.srv import GetParameters

PREDICTOR_PARAMS = ('model', 'num_samples', 'predictor_period', 'inference_threads', 'mounting_file')
CONTROL_PARAMS = ('vision_gain', 'vision_deadband', 'vision_max_rate', 'tag_calibration_file')
CHECKS = ('base_command', 'predictor', 'rate', 'tag')


def param_value(v):
    """Python value of an rcl_interfaces ParameterValue."""
    return {1: v.bool_value, 2: v.integer_value, 3: v.double_value, 4: v.string_value}.get(v.type)


def get_params(node, name, names, timeout=3.0):
    client = node.create_client(GetParameters, f'{name}/get_parameters')
    if not client.wait_for_service(timeout_sec=timeout):
        return None
    future = client.call_async(GetParameters.Request(names=list(names)))
    end = time.time() + timeout
    while not future.done() and time.time() < end:
        rclpy.spin_once(node, timeout_sec=0.05)
    if not future.done():
        return None
    return {n: param_value(v) for n, v in zip(names, future.result().values)}


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True)
    p.add_argument('--min-rate', type=float, default=15.0)
    p.add_argument('--max-clock-ms', type=float, default=10.0)
    p.add_argument('--min-tag-rate', type=float, default=10.0, help='processed frames/s on /gimbal/tag')
    p.add_argument('--min-tag-seen', type=float, default=80.0, help='%% of those frames with the tag')
    p.add_argument('--vision-gain', type=float, default=0.2, help='vision_gain of the series')
    p.add_argument('--seconds', type=float, default=6.0, help='listening time')
    p.add_argument('--only', nargs='+', choices=CHECKS, default=list(CHECKS))
    p.add_argument('--start-hint', default='', help='printed if no predictor is found')
    p.add_argument('--meta', help='write the results as YAML lines to this file')
    p.add_argument('--rate-only', action='store_true', help='print only the predictions/s')
    a = p.parse_args()

    rclpy.init()
    node = rclpy.create_node('exp_check')
    ages, n_pred = [], [0]
    node.create_subscription(TwistStamped, '/base_command', lambda m: ages.append(
        time.time() - m.header.stamp.sec - m.header.stamp.nanosec * 1e-9), 10)
    if 'rate' in a.only:
        node.create_subscription(BaseMotionCandidates, '/gimbal/prediction',
                                 lambda m: n_pred.__setitem__(0, n_pred[0] + 1), 10)
    tags = []      # (detected, dx, dy)
    if 'tag' in a.only:
        node.create_subscription(TagObservation, '/gimbal/tag',
                                 lambda m: tags.append((m.detected, m.dx, m.dy)), 10)

    # Discovery first (~1 s), then count for the rest of the time.
    t0 = time.time()
    while time.time() - t0 < 1.0:
        rclpy.spin_once(node, timeout_sec=0.05)
    ages.clear()
    tags.clear()
    n_pred[0] = 0
    t_count = time.time()
    params, n_predictors, queried = None, 0, 'predictor' not in a.only
    control = get_params(node, '/gimbal_control', CONTROL_PARAMS) if 'tag' in a.only else None
    while time.time() - t_count < a.seconds - 1.0:
        rclpy.spin_once(node, timeout_sec=0.05)
        if not queried and time.time() - t0 >= 2.5:   # nodes on the other Pi need a moment to be discovered
            queried = True
            n_predictors = sum(1 for name, ns in node.get_node_names_and_namespaces()
                               if name == 'predictor' and ns == '/')
            if n_predictors == 1:
                params = get_params(node, '/predictor', PREDICTOR_PARAMS)
    elapsed = time.time() - t_count
    rate = n_pred[0] / elapsed
    node.destroy_node()
    rclpy.try_shutdown()

    if a.rate_only:
        print(f'{rate:.1f}')
        return 0

    ok, meta = True, []
    if 'base_command' in a.only:
        if len(ages) < 10:
            print('ERROR: no /base_command. Start base_command on the robot Pi first '
                  '(ros2 launch base_command base_command.launch.py)')
            ok = False
        else:
            ages.sort()
            age_ms = 1e3 * ages[len(ages) // 2]
            msg_rate = len(ages) / (a.seconds - 1.0)
            print(f'/base_command: {msg_rate:.1f} /s, receive time - stamp {age_ms:+.1f} ms (median)')
            meta += [f'base_command_rate: {msg_rate:.1f}', f'base_command_rx_minus_stamp_ms: {age_ms:.1f}']
            if abs(age_ms) > a.max_clock_ms:
                print(f'ERROR: more than {a.max_clock_ms:.0f} ms: the Pis clocks are not synced '
                      '(chronyc tracking, NETWORK.md)')
                ok = False
    if 'predictor' in a.only:
        if n_predictors == 0:
            print(f'ERROR: no /predictor. Start it on the robot Pi:  {a.start_hint}')
            print('       (or run the scripts with PREDICTOR=local)')
            ok = False
        elif n_predictors > 1:
            print(f'ERROR: {n_predictors} nodes named /predictor; stop all but one')
            ok = False
        elif params is None:
            print('ERROR: /predictor does not answer the parameter request')
            ok = False
        else:
            print(f'predictor: model {params["model"]}, M {params["num_samples"]}, '
                  f'period {params["predictor_period"]} s, {params["inference_threads"]} thread(s)')
            meta.append('predictor:')
            meta += [f"  {k}: '{v}'" for k, v in params.items()]
            if params['model'] != a.model:
                print(f"ERROR: the predictor uses model '{params['model']}', the experiment '{a.model}'")
                ok = False
    if 'rate' in a.only:
        print(f'/gimbal/prediction: {rate:.1f} /s')
        meta.append(f'prediction_rate_at_rest: {rate:.1f}')
        if rate < a.min_rate:
            print(f"ERROR: fewer than {a.min_rate:.0f} predictions/s (predictor log: 'inference took', 'no context')")
            ok = False
    if 'tag' in a.only:
        if control is None:
            print('ERROR: /gimbal_control does not answer the parameter request')
            ok = False
        else:
            meta.append('image_feedback:')
            meta += [f"  {k}: '{v}'" for k, v in control.items()]
            if abs(control['vision_gain'] - a.vision_gain) > 1e-9 or not control['tag_calibration_file']:
                print(f"ERROR: gimbal_control has vision_gain {control['vision_gain']} and tag_calibration_file "
                      f"'{control['tag_calibration_file']}'; the series needs gain {a.vision_gain} and a file")
                ok = False
        tag_rate = len(tags) / elapsed
        seen = [t for t in tags if t[0]]
        seen_pct = 100.0 * len(seen) / max(len(tags), 1)
        line = f'/gimbal/tag: {tag_rate:.1f} frames/s, tag in {seen_pct:.0f} %'
        if seen:
            dx = sorted(t[1] for t in seen)[len(seen) // 2]
            dy = sorted(t[2] for t in seen)[len(seen) // 2]
            line += f', offset dx {dx:+.0f} dy {dy:+.0f} px (median)'
            meta += [f'tag_offset_at_rest_px: [{dx:.1f}, {dy:.1f}]']
        print(line)
        meta += [f'tag_rate_at_rest: {tag_rate:.1f}', f'tag_seen_pct_at_rest: {seen_pct:.0f}']
        if tag_rate < a.min_tag_rate:
            print(f'ERROR: fewer than {a.min_tag_rate:.0f} tag frames/s (vision node not running, camera '
                  "held by cam_stream/tag_logger, or the Pi overloaded; launch log 'vision')")
            ok = False
        elif seen_pct < a.min_tag_seen:
            print(f'ERROR: the tag is in only {seen_pct:.0f} % of the frames (< {a.min_tag_seen:.0f} %): '
                  'aim the robot at the tag')
            ok = False
    if a.meta:
        with open(a.meta, 'w') as f:
            f.write('\n'.join(meta) + '\n')
    return 0 if ok else 1


if __name__ == '__main__':
    sys.exit(main())
