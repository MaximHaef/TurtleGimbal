# Changes needed in Bravo_Team

The implementation now uses the robot's body-velocity command as the model input instead of wheel angular-speed commands. The reason is the Kobuki (TurtleBot 2) base: its driver takes `(v, ω_z)` on `/commands/velocity`, and its serial protocol has no per-wheel command. The firmware drives the wheels from a (speed, radius) pair. Section and equation numbers below refer to [Bravo_Team.md](Bravo_Team.md) / `../Bravo_Team.pdf`.

Sections 1–5 do not change the method: eqs. (3), (4) and (6)–(10) keep their form, and only the input u, eq. (5) and the wording that refers to them change. Like the paper, the implementation predicts only the base angular velocity (d_r = 3). Section 6 records that an earlier extension to the accelerometer was dropped, so the paper needs no change there. Section 7 changes the context and the residual targets used for training. Section 8 changes the gimbal kinematics (eqs. 1, 2) to the axis order and mounting measured on the hardware. Section 9 changes the motor interface from velocity mode to position setpoints; eq. (10) keeps its form, and a new eq. (11) integrates its output. Section 10 removes IMU B: the gimbal has one IMU, on its base, and the paper can call it just "the IMU". Section 11 uses the measured base rate in the controller: it is the feedback-only baseline and the fallback when no prediction is valid, and each joint gets its own look-ahead T_a. It also records an offline check of anchoring the prediction on the live gyro, which is not adopted. Section 12 replaces the orientation error e_R by image feedback from an AprilTag offset, on yaw and pitch.

## 1. Input definition

**Table I, row u_k**

- Old: `u_k` | Right/left wheel angular-speed commands | rad/s
- New: `u_k` | Commanded forward speed and yaw rate | m/s, rad/s

**Sec. II-B-1 (Physical Model), first paragraph and eq. (5)**

Old: "The physical model describes the planar motion of the differential-drive robot using the commanded angular velocities of its right and left wheels. These commands form the input vector u = [Ω_R^cmd, Ω_L^cmd]^T. The corresponding desired forward speed and yaw rate are given by (5)."

New (proposal):

> The physical model describes the planar motion of the differential-drive robot using its commanded forward speed and yaw rate, which form the input vector $\mathbf{u} = [v^{\mathrm{cmd}}, \omega^{\mathrm{cmd}}_z]^T$. The base firmware converts this command into right and left wheel speeds $v_{R,L} = v^{\mathrm{cmd}} \pm \tfrac{b}{2}\,\omega^{\mathrm{cmd}}_z$ and limits them to $v_{\max}$. When a wheel exceeds the limit, both are scaled by the same factor, which preserves the turning radius:
>
> $$
> s = \min\!\left(1,\ \frac{v_{\max}}{\max(|v_R|, |v_L|)}\right), \qquad
> \bar v^{\mathrm{cmd}} = s\,v^{\mathrm{cmd}}, \qquad
> \bar\omega^{\mathrm{cmd}}_z = s\,\omega^{\mathrm{cmd}}_z. \tag{5}
> $$

Eq. (6) then uses $\bar v^{\mathrm{cmd}}$ and $\bar\omega^{\mathrm{cmd}}_z$ in place of $v^{\mathrm{cmd}}$ and $\omega^{\mathrm{cmd}}_z$.

Simpler alternative: drop eq. (5) entirely and state that commands are kept within the wheel-speed limit, so (6) is driven by $\mathbf{u}$ directly. The equation numbers from (6) onward then shift down by one.

**Implementation:** The scaling is applied by the `base_command` relay on the robot Pi before the command reaches the driver, and the predictor uses the scaled command. If the paper keeps the saturation form, it can describe the input as "the executed command after wheel-speed saturation."

**Note:** The scaling matches the radius-preserving behaviour assumed for the Kobuki firmware. The value of v_max (about 0.7 m/s) and the scaling behaviour still need to be verified on the robot before the paper states them.

## 2. Wording that refers to wheel commands

| Location | Old | New |
|---|---|---|
| Abstract | "a wheel-command-based physical model" | "a velocity-command-based physical model" |
| Sec. I, last paragraph (line 19) | "predicts robot base motion from wheel commands" | "predicts robot base motion from velocity commands" |
| Sec. II-B, after eq. (3) | "The wheel command is assumed constant over the prediction horizon." | "The velocity command is assumed constant over the prediction horizon." |

"wheel slip" in Sec. II-B-2 stays as it is.

## 3. Table II

| Parameter | Change |
|---|---|
| Wheel radius r | Remove from the model. It is still needed in practice to convert measured wheel speeds into v and ω_z (system identification, residual targets); keep it only if that is described in the paper |
| Track width b | Keep if the saturation form of eq. (5) is used; otherwise same as r |
| Wheel-speed limit v_max | Add (m/s) if the saturation form of eq. (5) is used |

## 4. Optional additions

- **Sec. II-B-2 (Learned Model):** The context C_k = (u_k, ω_{k-H+1:k}) now mixes m/s and rad/s. A sentence that inputs are normalized before entering the network would make this explicit.
- **Sec. II-D (Development Procedure) / Fig. 3:** τ_v and τ_ω are identified from step responses in v_cmd and ω_z,cmd. Fig. 3 needs no change unless it names wheel commands.
- **Sec. II (robot description):** The Kobuki base has a built-in gyro. The paper's statement that the IMUs are part of the gimbal is still correct, but if the Kobuki gyro is used later (as context or as a reference), it has to be mentioned here and in Fig. 2.
- **Fig. 2:** No change needed. The input is labelled only with the symbol u_k.

## 5. Physical model output and initial state

The implementation goes beyond the paper's planar model in two ways:

- **Translational acceleration.** Besides the angular velocity [0, 0, ω_z], the physical model in the predictor node also outputs the base's translational acceleration in the base frame, [dv/dt, v·ω_z, 0] (forward plus centripetal, without gravity). The method does not use it (Section 6), so the paper needs no change.
- **Initial state.** The rollout (4) starts from $\hat x_{k|k} = x_k$. In the implementation, x_k is measured at the command time t_k: v from wheel odometry and ω_z from IMU A (Section 7). The paper does not say where x_k comes from. A short statement in Sec. II-B would close that gap.

## 6. Accelerometer prediction (dropped)

An earlier version of this document extended the method to also predict the IMU A accelerometer reading (specific force at IMU A, d_r = 6) and to turn it into a torque feedforward τ_ff = G(q) â(t + T_τ) through a gimbal load model. That extension is dropped: the predictor predicts only the base angular velocity, as in the paper. The paper therefore keeps d_r = 3, the state and L of Sec. II-B, the abstract, Table I and II, Fig. 2 and eqs. (8)–(10) as they are, and gets no eq. (11) and no T_τ. The old text is in the git history of this file.

The accelerometer is not used by the predictor at all, neither as target nor as context (Section 7). It is only recorded, for the IMU A calibration and the mounting rotation ${}^B R_A$.

## 7. Training context and residual targets

Implemented in `tools/flow_predictor/dataset.py`. The reasons come from the runs of 2026-11-30 and 2026-12-01 (lab floor).

**Context (Sec. II-B, Sec. II-B-2).** The paper uses $\mathcal{C}_k = (u_k, \boldsymbol\omega_{k-H+1:k})$. The implementation uses

$$
\mathcal{C}_k = (u_{k-L+1:k},\ v_k,\ \boldsymbol\omega_{k-H+1:k}),
$$

with $\boldsymbol\omega$ the IMU A gyro in B. Two additions:

- **Command history** $u_{k-L+1:k}$ (L = 15 messages, 0.3 s): the base reacts about 80–100 ms after a command (lag of highest correlation between command and IMU A yaw rate). With $u_k$ alone, a command issued just now and one issued 100 ms ago look the same until the base moves.
- **Forward speed** $v_k$ from odometry: start value of the rollout, which the IMU history does not contain.

The IMU A accelerometer history is not in the context: the predicted quantity is the gyro, and the accelerometer is much noisier (wheel and floor vibration). Whether it helps on uneven ground is open (ARCHITECTURE.md §7).

**Residual (eq. 3, 4 and Sec. II-B-2).** The paper trains on one-step residuals $r_{k+j} = L^\top(x_{k+j+1} - f(x_{k+j}, u_{k+j}))$ with the recorded commands. The implementation uses the trajectory residual of the rollout that is run at inference, with $u_k$ held:

$$
R_{k,j} = \boldsymbol\omega_{k+j} - \hat{\boldsymbol\omega}^{\mathrm{phys}}_{k+j|k}, \qquad j = 1, \dots, F,
$$

with $\boldsymbol\omega$ the IMU A gyro in B ($d_r = 3$), and the prediction is $\hat{\boldsymbol\omega}_{k+j|k} = \hat{\boldsymbol\omega}^{\mathrm{phys}}_{k+j|k} + \hat R_{k,j}$. With $u_k$ held, this is the one-step form up to an invertible linear map. Reasons:
- The physical model reacts at once, the base after its dead time. With the recorded $u_{k+j}$, every command change inside the horizon puts a spike into the residual that the context cannot predict, and at inference $u$ is held anyway.
- One-step residuals difference successive noisy gyro samples.

**Initial state (changes Section 5).** $\omega_z$ at $t_k$ is the newest IMU A sample (in B) instead of the Kobuki gyro, which lags IMU A by 40–50 ms. $v$ still comes from odometry. The predictor node does the same when a model is selected; with `model: none` (physical model only) it still starts from the Kobuki gyro.

**Which command is $t_k$ (predictor node, 2026-12-09).** In training, every command stamp is a $t_k$, and the newest IMU A sample at or before it is at most about one IMU period older. Live, the node uses the newest command that IMU A already covers (stamp ≤ newest IMU A stamp + one IMU period, `context.covered_command`), not simply the newest command. On the gimbal Pi this is the same thing, because the commands arrive over the cable after IMU A. With the predictor on the robot Pi the commands are local and IMU A arrives later; the newest command then failed the context check ("newest IMU A sample more than 30 ms before $t_k$") in about half of the steps. The prediction now starts from a command a few milliseconds older, which the 200 ms horizon covers. If IMU A lags the newest command by more than `state_timeout` (0.1 s), there is no prediction (IMU stopped or clocks not synced). The paper's $t_k$ ("the time of the latest command") needs no change: the latest command *for which the IMU history is complete*.

## 8. Gimbal axis order and mounting (Sec. II-A, eqs. 1, 2)

Measured on the hardware on 2026-12-03 and 2026-12-04 (PR #9; `src/gimbal_control/gimbal_control/kinematics.py`, `tools/gimbal_can/README.md`). The paper calls its axis sequence "an explicit hardware assumption, to be verified". The check found two differences.

**Axis order.** The middle joint is roll and the inner joint is pitch, not the other way round. The joint vector stays $\mathbf{q} = [\psi, \theta, \phi]^T$ (yaw, pitch, roll) in this order, so Table I, $\dot{\mathbf{q}}$ and eq. (10) do not change. Only the order of the rotations along the chain changes.

Sec. II-A, second paragraph:

- Old: "the outer yaw, middle pitch, and inner roll joints rotate about the base $z$-axis, subsequent local $y$-axis, and subsequent local $x$-axis, respectively."
- New: "the outer yaw, middle roll, and inner pitch joints rotate about the base $z$-axis, subsequent local $x$-axis, and subsequent local $y$-axis, respectively."

Eq. (1):

$$
{}^W R_C = {}^W R_B \, {}^B R_G \, R_z(\psi) \, R_x(\phi) \, R_y(\theta) \, R_0. \tag{1}
$$

(${}^B R_G$ is explained under "Mounting" below.)

Eq. (2), in the gimbal base frame G. The columns still follow $\mathbf{q}$ (yaw, pitch, roll):

$$
J^G_\omega(\mathbf{q}) = \begin{bmatrix} 0 & -\sin\psi\cos\phi & \cos\psi \\ 0 & \cos\psi\cos\phi & \sin\psi \\ 1 & \sin\phi & 0 \end{bmatrix}, \qquad
J^B_\omega(\mathbf{q}) = {}^B R_G \, J^G_\omega(\mathbf{q}). \tag{2}
$$

Hand check (also a unit test): at $\psi = 0$, $\phi = 30°$, $\theta = 0$, a base rate of 20 °/s about G $y$ gives $\dot{\mathbf{q}}_{\mathrm{ff}}$ = (yaw +11.55, pitch −23.09, roll 0) °/s.

Singularity (Sec. II-A, last paragraph, and ARCHITECTURE.md §6 "Jacobian singularity"):

- Old: "The Jacobian is singular when $\cos\theta = 0$."
- New: "The Jacobian is singular when $\cos\phi = 0$." ($|\det J| = |\cos\phi|$.) The mechanical range must keep **roll** away from ±90°. The stabilisation tests limit roll to ±20° by default and at most ±30°. With the roll motor limp, roll falls to about −90°, close to the singularity.

The sentence "the axis sequence used here is an explicit hardware assumption, to be verified together with joint offsets and mounting alignment" can say instead that the sequence was verified on the hardware.

**Mounting.** The paper assumes "an aligned mounting frame". On this robot the gimbal is turned −90° about $z$: at yaw 0 the camera looks to the Kobuki's right. The gimbal base frame G (x = camera direction at yaw 0, z up) is therefore related to the robot frame B by

$$
{}^B R_G = R_z(-90°), \qquad \text{i.e. } x_G = -y_B .
$$

Before this correction, pitch reacted to left/right tilts of the Kobuki instead of forward/back tilts. With $J^B_\omega = {}^B R_G J^G_\omega$ as in (2), eqs. (2) and (10) keep their form in the base frame B. The implementation instead rotates the IMU A rate into G ($\boldsymbol\omega_G = {}^G R_B\,\boldsymbol\omega_B$) and uses $J^G_\omega$. Both give the same $\dot{\mathbf{q}}$, because $J^\#_\lambda$ does not change when the output frame is rotated. ${}^B R_G$ is a mounting constant, like $R_0$ and ${}^B R_A$. For Table II, it can be listed as such or folded into the text ("the gimbal base is rotated by −90° about $z$").

Not paper changes: the motor IDs (1 yaw, 2 roll, 3 pitch) and the motor-to-joint signs (+1, −1, +1) belong to the motor driver.

## 9. Motor interface: position setpoints instead of velocity mode (Sec. II, II-C, II-D)

**What changes.** The paper drives the gimbal motors in velocity mode with $\dot{\mathbf{q}}_{\mathrm{cmd}}$ (Sec. II, Fig. 2). The implementation integrates $\dot{\mathbf{q}}_{\mathrm{cmd}}$ on the gimbal computer into a joint-angle setpoint $\mathbf{q}_{\mathrm{ref}}$ and sends that to the motor drivers in position mode, every control period. Eq. (10) and the predicted feedforward keep their form; only the last step to the motors changes.

**Why.**
- The gimbal motors are direct-drive brushless motors (JC2804) with integrated drivers. Each driver closes a position loop around a velocity PI loop and a current loop, using its own encoder. The absolute-position command over CAN is verified on the hardware (`tools/gimbal_can/README.md`); the velocity command is documented but not yet tested.
- **Fail-safe behaviour.** In position mode a motor holds its last setpoint when the gimbal computer, the control loop or the CAN link fails. In velocity mode it keeps turning at the last commanded rate, and the drivers have no command timeout. This matters for the safe stop (ARCHITECTURE.md F10).
- **Joint-angle limits** become a clip of $\mathbf{q}_{\mathrm{ref}}$, which the driver then enforces itself.

Velocity mode stays possible (driver register 0x0060 = 1, speed in register 0x0021); it can be added later for comparison.

**Sec. II-C, new eq. (11) after eq. (10) (proposal):**

> The motor drivers run in position mode. The limited joint-rate command is integrated into a joint-angle setpoint,
>
> $$
> \mathbf{q}_{\mathrm{ref},k+1} = \mathrm{clip}\!\left(\mathbf{q}_{\mathrm{ref},k} + \Delta t\,\dot{\mathbf{q}}_{\mathrm{cmd},k},\ \mathbf{q}_{\min},\ \mathbf{q}_{\max}\right), \qquad \mathbf{q}_{\mathrm{ref},0} = \mathbf{q}(t_0), \tag{11}
> $$
>
> which the drivers' position loops follow. To prevent wind-up when a motor saturates or is blocked, $\mathbf{q}_{\mathrm{ref}}$ is kept within $e_{\max}$ of the measured joint angles.

(Eq. 11 is free since the accelerometer extension was dropped, Section 6.)

**Effect on the delay.** A position loop follows a moving setpoint with a lag (for a proportional position loop with gain $K_p$, the following error is $\dot{\mathbf{q}}/K_p$), and the driver's trajectory profile limits its acceleration. Both become part of the actuation delay $T_a$. Since $T_a$ is measured end-to-end (from $\mathbf{q}_{\mathrm{ref}}$ to the joint motion) and the feedforward uses $\hat{\boldsymbol\omega}(t + T_a)$, the method does not change; only $T_a$, and with it the required horizon $F\,\Delta t$, may become larger. Prediction errors integrate into an angle error in both modes; the feedback removes it.

**Sections to adjust**

| Location | Old | New (proposal) |
|---|---|---|
| Sec. II, third paragraph (after Fig. 1) | "Their combined joint-rate command drives the motors in velocity mode; [...] Command limiting is included in the motor-command path." | "Their combined joint-rate command is integrated into joint-angle setpoints, which the motor drivers follow in position mode; [...] Command limiting is included in the motor-command path." |
| Fig. 2 | Block "Motors / velocity mode", input $\dot{\mathbf{q}}_{\mathrm{cmd}}$ | Add an integrator block (eq. 11) between the sum and the motors; the motors block reads "Motors / position mode" with input $\mathbf{q}_{\mathrm{ref}}$. The encoder signal $\mathbf{q}$ to the kinematics stays |
| Table I | – | New row: $\mathbf{q}_{\mathrm{ref}}$ \| Joint-angle setpoint sent to the motor drivers \| rad. Optionally also a row for $\dot{\mathbf{q}}_{\mathrm{cmd}}$, which (10) uses but Table I does not list |
| Sec. II-C, after eq. (10) | "$\mathrm{Limit}$ enforces joint-angle, velocity, and acceleration constraints." | "$\mathrm{Limit}$ enforces joint-rate and joint-acceleration constraints; the joint-angle constraints are applied to the setpoint in (11)." Then the new text with eq. (11) |
| Sec. II-C, last paragraph | "An IMU-based inner loop is planned, subject to the motor-driver interface." | Superseded by Section 10: the sentence is deleted (there is no camera IMU). The measured base rate enters the controller as in Section 11 |
| Sec. II-C, first paragraph | "the prediction horizon must cover the actuation time" | No change needed. Optionally: "the actuation time, including the position loop's following lag" |
| Table II, row $T_a$ | Actuation delay | Unchanged; the meaning widens to "from setpoint to joint motion". Optionally add $e_{\max}$ (anti-wind-up bound, rad) |
| Sec. II-D, first paragraph | "Motor proportional–integral (PI) gains remain fixed after initial tuning" | "The motor drivers' position and velocity gains and trajectory limits remain fixed after initial tuning" |
| Fig. 3 | Box "Tune motor PI gains (keep them fixed)" | "Tune motor driver gains (keep them fixed)" |
| Abstract, Sec. I | "feedforward joint-rate commands", "motors respond with a delay" | No change: the commands are still joint rates (before eq. 11), and the delay statement still holds |

**Still to check on the hardware** (before the paper states numbers):
- How the drivers' trapezoidal position mode (current setting, ControlMode 2) behaves when the setpoint changes every control period. If the motion is not smooth, use a plain position mode, if the driver has one (register 0x0060), or velocity mode.
- $T_a$ of this path: command a ramp in $\mathbf{q}_{\mathrm{ref}}$ and fit the lag of the encoder angle.

Not paper changes: the CAN frames, register numbers and driver parameters (position gain, trapezoid limits) belong to the motor driver (`tools/gimbal_can/README.md`).

## 10. One IMU: IMU B removed (Abstract, Sec. II, II-B, II-C, Fig. 2)

**What changes.** The gimbal has a single IMU, on the gimbal base (until now "IMU A"). There is no IMU in the camera frame ("IMU B"). The paper can drop the letters and call it **the IMU** (or "the gimbal-base IMU" where the location matters).

**Why.** IMU B is not part of the hardware. Camera motion is evaluated with the camera image instead (AprilTag check, `tools/gimbal_can/tag_check.py`) and, as a model-based estimate, from the IMU and the encoders, ᶜω_C = ᴮR_Cᵀ(ᴮω_B + J q̇) (`kinematics.camera_rate_estimate`). That estimate depends on the kinematic model, so it is not an independent measurement. The "IMU-based inner loop" that the paper plans on the camera platform therefore goes away. Its role, reacting to measured motion at the control rate, is taken by the measured base rate in the controller (Section 11).

**Sections to adjust**

| Location | Old | New (proposal) |
|---|---|---|
| Abstract | "Visual orientation feedback corrects residual errors, with an inertial measurement unit-based inner loop planned for disturbance rejection." | "Without a valid prediction, the controller uses the measured base angular velocity instead; visual orientation feedback corrects residual errors." |
| Sec. II, third paragraph | "Inertial measurement unit (IMU) A measures angular velocity at the gimbal base, while IMU B measures residual motion on the camera platform." | "An inertial measurement unit (IMU) on the gimbal base measures the base angular velocity." |
| Sec. II, third paragraph | "The feedback block includes the planned IMU-based inner loop; the control equations specify the visual outer-loop contribution." | "The feedback block is the visual orientation feedback." |
| Sec. II, fourth paragraph (Fig. 2 text) | "$\boldsymbol\omega^{\mathrm{gyr}}$ denotes the IMU A gyroscope measurement" | "$\boldsymbol\omega^{\mathrm{gyr}}$ denotes the IMU gyroscope measurement" |
| Fig. 2 | Blocks/labels "IMU A" and "IMU B" | One block "IMU (gimbal base)"; no IMU on the camera platform. The new gyro path to the controller is in Section 11 |
| Sec. II-B, before eq. (8) | "given the IMU A gyroscope measurements up to $k+j$" | "given the IMU gyroscope measurements up to $k+j$" |
| Sec. II-C, last paragraph | "An IMU-based inner loop is planned, subject to the motor-driver interface." | Delete (this replaces the proposal of Section 9 for that sentence) |
| Fig. 3, if it names IMU A or IMU B | | "IMU" |

Not paper changes: the code, topics and files keep the name `imu_a` (`/gimbal/imu_a`, node `imu_a`, `imu_a_calibration.yaml`) and the mounting keeps its symbol ᴮR_A (A = the IMU's sensor frame), so recorded bags and exported models stay valid. In the earlier sections of this file, "IMU A" means this IMU.

## 11. Measured base rate in the controller; look-ahead per joint (Sec. II-C, eq. 10, Sec. II-D, Tables I, II)

**What changes.**

1. **Feedback-only uses the measured base rate.** In feedback-only operation the feedforward of eq. (10) takes the newest gyro sample instead of the prediction: $\dot{\mathbf{q}}_{\mathrm{ff}} = -J^\#_\lambda\,\boldsymbol\omega^{\mathrm{gyr}}(t_s)$, where $t_s$ is the time of that sample. This is the stabilisation that already runs on the hardware (`tools/gimbal_can/imu_stab.py`, 2026-12-04/05).
2. **Fallback.** Prediction-assisted control uses this measured rate whenever the newest prediction does not reach $t + T_a$ (predictor late or stopped), instead of $\dot{\mathbf{q}}_{\mathrm{ff}} = 0$.
3. **Look-ahead per joint.** The joints respond with different delays, so joint $i$ uses its own $T_{a,i}$, measured from the setpoint of eq. (11) to the joint motion:
$$
\dot q_{\mathrm{ff},i} = -\mathbf{e}_i^\top J^\#_\lambda\,{}^B\hat{\boldsymbol\omega}_{B/W}(t + T_{a,i}).
$$
With one common $T_a$ this is eq. (10) unchanged.

With prediction, eq. (10) keeps the paper's form: the weighted mean of eq. (9) at $t + T_{a,i}$.

**Why.**
- **A fair baseline.** On the hardware, the measured-rate feedforward alone removes most of the base rotation: camera rotation −82 % (AprilTag) and −94 to −97 % (IMU + encoders). Its error comes from the lag between base motion and joint motion: about 60 ms for yaw and 40 ms for pitch/roll, roughly 5° at 80 °/s (`tools/gimbal_can/README.md`). That lag is what the prediction is meant to remove.
  - If "feedback-only" meant only the visual loop, the comparison would mostly measure the value of the IMU, not of the prediction.
  - The visual loop alone cannot remove fast shake: 15 fps and about 0.1 s latency.
- **Robustness.** On the Pi, inference occasionally takes up to 149 ms (`bags/predictor_test_20261205/TESTING_RESULTS.md`). With the measured rate as fallback, stabilisation continues through such gaps.
- **Different delays.** Measured lag: yaw 60 ms, pitch/roll 40 ms.

**Evaluated, not adopted: anchoring the prediction on the live gyro.** A variant keeps the newest gyro sample and adds only the change the prediction expects:
$$
\boldsymbol\omega_{\mathrm{ff}} = \hat{\boldsymbol\omega}(t + T_a) + K\big(\boldsymbol\omega^{\mathrm{gyr}}(t_s) - \hat{\boldsymbol\omega}(t_s)\big).
$$
$K = 0$ is eq. (9) and $K = 1$ is the fully anchored form. It was tested offline with `tools/flow_predictor/replay_weighting.py` (method `anchored`, $K = 1$) on the held-out test runs. Setup: `unet_m_all`, M = 8, N = 4, $p_0 = 0.01$, $p_1 = 0$, predictor period 50 ms. Yaw RMSE in rad/s:

| $T_a$ | Run | Live gyro held | Eq. (9), $K = 0$ | Anchored, $K = 1$ | Best $K$ (least squares) |
|---|---|---|---|---|---|
| 20 ms | gimbal_floor_s5 | 0.067 | 0.040 | 0.040 | 0.52 (RMSE 0.037) |
| 40 ms | gimbal_floor_s5 | 0.117 | **0.047** | 0.058 | −0.02 |
| 60 ms | gimbal_floor_s5 | 0.155 | **0.050** | 0.063 | −0.16 |
| 20 ms | chopsticks_random_s5 | 0.094 | 0.061 | 0.057 | 0.62 (RMSE 0.054) |
| 40 ms | chopsticks_random_s5 | 0.145 | **0.070** | 0.079 | 0.18 |
| 60 ms | chopsticks_random_s5 | 0.165 | **0.072** | 0.084 | 0.09 |

The roll and pitch rates (ω_x, ω_y) behave the same: eq. (9) is best, and holding the live gyro is worst.

- At the measured delays (40–60 ms), anchoring makes the prediction worse. The best K is close to 0, and fitting it gains less than 1 %. Only at 20 ms does $K \approx 0.6$ help, by about 10 %.
- Reason: the eq. (8) weights already pull the mean towards the newest gyro samples. What remains of the newest sample's deviation is mostly vibration, which does not persist for 40 ms.
- The paper therefore keeps eq. (9). The implementation keeps $K$ as a parameter (`innovation_gain`, default 0), so it can be compared on the hardware.
- Caveats:
  - The replay makes the prediction available at $t_k$, without inference or transport time.
  - It scores against the gyro, which includes vibration the motors cannot follow.

**End-to-end check with real timing (dry run, `gimbal_control` with `dry_run`).** The inputs of the Pi test bag `pred_unet_m_20261205_2041` (keyboard driving, 140 s) were replayed. The predictor ran with `unet_m_all` and that day's IMU A mounting (group chopsticks_b), and the control node ran at 20 ms with T_a 50/40/40 ms. When used, the prediction was a median 76 ms old (p95 114 ms), because of the command age plus inference. It was used in 93 % of the ticks; in the rest, the fallback ran. RMSE of the base rate fed forward for yaw (T_a 50 ms), against the IMU rate measured at t + T_a, in rad/s, gimbal frame G:

| Axis | Live gyro (feedback-only) | Eq. (9), $K = 0$ | Anchored, $K = 1$ | Best $K$ |
|---|---|---|---|---|
| z (yaw) | 0.113 | **0.081** | 0.096 | 0.12 |
| y_G = x_B (robot roll) | 0.016 | **0.012** | 0.017 | 0.16 |
| x_G = −y_B (robot pitch) | 0.085 | 0.088 | **0.067** | 0.85 |

- **Yaw, the main disturbance:** eq. (9) beats the measured rate by 29 %, and K = 0 is right.
- **Robot pitch axis:** here the anchored form is better, unlike in the offline replay. The error of eq. (9) on this axis correlates with the yaw rate (slope 0.19). Possible causes are a remaining mounting error or a coupling that the network misses. On the hardware, `innovation_gain: [0, 1, 0]` (K on y_B only) is worth trying.
- **The mounting matters.** The same bag replayed with the predictions recorded on the Pi used `unet_m`'s R_BA, 7.9° from that day's mounting. That made the robot-pitch prediction 65 % worse than the measured rate (error slope 0.33 against the yaw rate). After IMU A is remounted, ᴮR_A must be measured again before the prediction is used (ARCHITECTURE.md §5.3).

**Proposed text, Sec. II-C, after eq. (10):**

> Each joint uses its own actuation delay $T_{a,i}$, measured from the setpoint to the joint motion. When the newest prediction does not cover $t + T_{a,i}$, and in feedback-only operation, the newest gyroscope sample $\boldsymbol\omega^{\mathrm{gyr}}(t_s)$ replaces ${}^B\hat{\boldsymbol\omega}_{B/W}(t + T_{a,i})$ in (10). The comparison between the two modes therefore isolates the effect of the prediction.

**Sections to adjust**

| Location | Old | New (proposal) |
|---|---|---|
| Sec. II-C, first paragraph | "the feedforward input is the predicted base angular velocity at $t + T_a$" | "the feedforward input of joint $i$ is the predicted base angular velocity at $t + T_{a,i}$" |
| Sec. II-C, eq. (10) | $\dot{\mathbf{q}}_{\mathrm{ff}} = -J^\#_\lambda\,{}^B\hat{\boldsymbol\omega}_{B/W}(t + T_a)$ | Per joint as above. Alternatively keep (10) and state it per joint in the text |
| Sec. II-C, after eq. (10) | – | The proposed text above |
| Table I, row $\hat{\boldsymbol\omega}$ | "Predicted base angular velocity at $t + T_a$" | "... at $t + T_{a,i}$ (per joint)". Optionally a new row $\boldsymbol\omega^{\mathrm{gyr}}$, "Measured base angular velocity (IMU gyroscope)", rad/s |
| Table II, row $T_a$ | Actuation delay | "Actuation delay per joint, setpoint to joint motion" |
| Fig. 2 | – | A path from the IMU gyro to the feedforward, with a switch "prediction / measured rate" |
| Sec. II-D, second paragraph; Abstract | "compare prediction-assisted and feedback-only stabilization" | Unchanged wording. Feedback-only is now defined in Sec. II-C (measured base rate plus visual feedback) |

**Still to check on the hardware:**
- $T_{a,i}$ from setpoint to joint motion: `tools/gimbal_can/actuation_delay.py` on the `stab_*.csv` logs of imu_stab or on a `gimbal_control` bag. The 40–60 ms above are from base motion to joint motion, which also includes the IMU sample age and the loop period.
- Prediction-assisted vs. feedback-only on the same scripted base motion (excitation sequences).
- Whether $K > 0$ helps on the hardware, first on the robot's pitch axis (`innovation_gain: [0, 1, 0]`).

## 12. Image feedback from an AprilTag offset instead of e_R (Sec. II-C, eq. 10, Fig. 2)

**What changes.** The paper's visual feedback is the orientation error $\mathbf{e}^C_R = \mathrm{Log}({}^C R_{C_d})^\vee$ with $\dot{\mathbf{q}}_{\mathrm{fb}} = J^\#_\lambda\,{}^B R_C\,K_R\,\mathbf{e}^C_R$. The implementation uses image-based feedback on the yaw and pitch joints instead. Its input is the pixel offset $\mathbf{e}_p = (d_x, d_y)$ of a fixed AprilTag from the image centre:
$$
\mathbf{d}_k = -J_p^{-1}\,\mathbf{e}_{p,k}, \qquad
\dot{\mathbf{q}}_{\mathrm{fb}}^{(\psi,\theta)}(t) = \mathrm{sat}\Big(k_v\big[\mathbf{d}_k - (\mathbf{a}(t) - \mathbf{a}(t_k))\big]\Big), \qquad \mathbf{a}(t) = \int_0^t \dot{\mathbf{q}}_{\mathrm{fb}}^{(\psi,\theta)}\,d\tau.
$$
- $J_p$ (px/rad, 2×2) is the image Jacobian of the yaw and pitch joints, measured by moving each joint by a small step. $\mathbf{d}_k$ is the joint correction that would centre the tag in frame $k$.
- $t_k$ is the exposure time of frame $k$. Subtracting the correction applied since $t_k$ removes the camera latency from the loop: only the error the frame still shows is corrected, so a late frame does not cause overshoot.
- $k_v$ is the gain (1/s), and sat limits the rate. Within a deadband, or without a tag, $\mathbf{d}_k = 0$.
- Roll gets no image feedback.

**Why.**
- This feedback runs on the hardware: `tools/gimbal_can/imu_stab.py` on 2026-12-05. With the IMU feedforward, the tag mean offset went from 83 px (drifting to 230 px) to about 5 px, and the shake dropped from 74/33 to 39/21 px (dx/dy std).
- The ROS node uses the same law, ported unchanged and checked to give identical rates (`gimbal_control/vision_feedback.py`).
- It needs no camera intrinsics, tag size or desired orientation ${}^C R_{C_d}$. $J_p$ is measured on the assembled gimbal, so it also absorbs the camera mounting.
- For small errors it is the 2-axis, image-space form of the paper's term. $J_p^{-1}\mathbf{e}_p$ approximates the yaw/pitch part of $J^\#_\lambda\,{}^B R_C\,\mathbf{e}^C_R$, and $k_v$ plays the role of $K_R$.
- It also removes what the IMU cannot see: gyro drift, model errors, and the image shift caused by camera translation. That last one is relevant: the camera is about 10 cm off the Kobuki's turning centre and the tag about 1 m away (`tools/gimbal_can/README.md`).

**Proposed text, Sec. II-C, replacing the definition of $\mathbf{e}^C_R$ and the second line of (10):**

> Visual feedback uses a fixed fiducial (AprilTag). Let $\mathbf{e}_{p,k}$ be its pixel offset from the image centre in frame $k$, exposed at $t_k$, and let $J_p$ be the image Jacobian of the yaw and pitch joints, identified by small joint steps. The correction $\mathbf{d}_k = -J_p^{-1}\mathbf{e}_{p,k}$ is applied as $\dot{\mathbf{q}}_{\mathrm{fb}} = \mathrm{sat}(k_v[\mathbf{d}_k - (\mathbf{a}(t) - \mathbf{a}(t_k))])$, where $\mathbf{a}$ is the integral of $\dot{\mathbf{q}}_{\mathrm{fb}}$. The term $\mathbf{a}(t) - \mathbf{a}(t_k)$ removes the correction already applied since the exposure, so image latency does not cause overshoot.

**Sections to adjust**

| Location | Old | New (proposal) |
|---|---|---|
| Sec. II-C, second paragraph | Definition of $\mathbf{e}^C_R$ | The text above |
| Eq. (10), second line | $\dot{\mathbf{q}}_{\mathrm{fb}} = J^\#_\lambda\,{}^B R_C\,K_R\,\mathbf{e}^C_R$ | $\dot{\mathbf{q}}_{\mathrm{fb}}$ as above (yaw, pitch; roll 0) |
| Sec. II-C, last paragraph | "Visual correction must account for image timestamps, moving objects, and translation-induced parallax. Initial tests will use static, distant scenes ..." | "The fiducial must be static. Image timestamps are handled by the latency term; translation-induced image motion is corrected like rotation." |
| Table I / II | $\mathbf{e}^C_R$, $K_R$ | $\mathbf{e}_p$ (px), $J_p$ (px/rad), $k_v$ (1/s), deadband (px) |
| Fig. 2 | "Vision: $\mathbf{e}_R$" | "Vision: tag offset $\mathbf{e}_p$" |

Values used on the hardware: $k_v = 2$ s⁻¹ (gain 0.2, time constant 0.5 s), deadband 12 px, rate limit 30 °/s, 15 fps at 960×540, exposure 50 ms before the grab time. $J_p$ measured on 2026-12-05 was about 21.8 px/° for yaw and −11.4 px/° for pitch (motor degrees).

Not paper changes: the ROS message `TagObservation` on `/gimbal/tag`, and the camera handling (reader thread, reopen, detection on a half-size image).
