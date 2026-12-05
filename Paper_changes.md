# Changes needed in Bravo_Team

The implementation now uses the robot's body-velocity command as the model input instead of wheel angular-speed commands. The reason is the Kobuki (TurtleBot 2) base: its driver takes `(v, ω_z)` on `/commands/velocity`, and its serial protocol has no per-wheel command. The firmware drives the wheels from a (speed, radius) pair. Section and equation numbers below refer to [Bravo_Team.md](Bravo_Team.md) / `../Bravo_Team.pdf`.

Sections 1–5 do not change the method: eqs. (3), (4) and (6)–(10) keep their form, and only the input u, eq. (5) and the wording that refers to them change. Like the paper, the implementation predicts only the base angular velocity (d_r = 3). Section 6 records that an earlier extension to the accelerometer was dropped, so the paper needs no change there. Section 7 changes the context and the residual targets used for training. Section 8 changes the gimbal kinematics (eqs. 1, 2) to the axis order and mounting measured on the hardware. Section 9 changes the motor interface from velocity mode to position setpoints; eq. (10) keeps its form, and a new eq. (11) integrates its output.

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
| Sec. II-C, last paragraph | "An IMU-based inner loop is planned, subject to the motor-driver interface." | "An IMU-based inner loop is planned. It acts through the same joint-angle setpoints, at the control rate, outside the drivers' own loops." |
| Sec. II-C, first paragraph | "the prediction horizon must cover the actuation time" | No change needed. Optionally: "the actuation time, including the position loop's following lag" |
| Table II, row $T_a$ | Actuation delay | Unchanged; the meaning widens to "from setpoint to joint motion". Optionally add $e_{\max}$ (anti-wind-up bound, rad) |
| Sec. II-D, first paragraph | "Motor proportional–integral (PI) gains remain fixed after initial tuning" | "The motor drivers' position and velocity gains and trajectory limits remain fixed after initial tuning" |
| Fig. 3 | Box "Tune motor PI gains (keep them fixed)" | "Tune motor driver gains (keep them fixed)" |
| Abstract, Sec. I | "feedforward joint-rate commands", "motors respond with a delay" | No change: the commands are still joint rates (before eq. 11), and the delay statement still holds |

**Still to check on the hardware** (before the paper states numbers):
- How the drivers' trapezoidal position mode (current setting, ControlMode 2) behaves when the setpoint changes every control period. If the motion is not smooth, use a plain position mode, if the driver has one (register 0x0060), or velocity mode.
- $T_a$ of this path: command a ramp in $\mathbf{q}_{\mathrm{ref}}$ and fit the lag of the encoder angle.

Not paper changes: the CAN frames, register numbers and driver parameters (position gain, trapezoid limits) belong to the motor driver (`tools/gimbal_can/README.md`).
