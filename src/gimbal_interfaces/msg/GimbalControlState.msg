# One tick of the gimbal control loop (gimbal_control node, ARCHITECTURE.md 4.3; Paper_changes.md §11).
# Joint vectors are ordered yaw, pitch, roll (rad, rad/s). Rates are in the gimbal base frame G.

std_msgs/Header header                         # stamp = tick time t (gimbal Pi clock)
string mode                                    # feedback_only | prediction_assisted (requested)
bool imu_valid                                 # false: no fresh IMU A sample, all joints held
bool prediction_used                           # the prediction covered t + T_a of every enabled joint
float64 imu_age                                # s, t - stamp of the IMU A sample used
float64 prediction_age                         # s, t - t_k of the newest prediction (NaN: none)
float64 effective_sample_size                  # eq. (8) weights of that prediction (NaN: none)
geometry_msgs/Vector3 omega_imu                # rad/s, IMU A gyro (live base rate)
geometry_msgs/Vector3 omega_pred_now           # rad/s, weighted mean at the IMU sample time (NaN: not used)
geometry_msgs/Vector3[3] omega_ff              # rad/s, base rate fed forward, one per joint (its own T_a)
float64[3] q                                   # measured joint angles (encoders)
float64[3] q_ref                               # setpoint sent to the motors (eq. 11)
float64[3] q_dot_imu                           # -J# omega_imu: the feedback_only command
float64[3] q_dot_ff                            # feedforward used (= q_dot_imu without prediction)
float64[3] q_dot_fb                            # visual feedback (0: not in this node yet)
float64[3] q_dot_cmd                           # applied rate after limits, (q_ref - previous q_ref) / dt
float64 compute_time                           # s, this tick without the CAN exchange
float64 can_time                               # s, CAN exchange of this tick
