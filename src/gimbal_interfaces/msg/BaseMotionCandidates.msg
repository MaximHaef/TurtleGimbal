# M candidate trajectories of the base angular velocity (predictor node, ARCHITECTURE.md 4.2):
# physical rollout (eq. 6) + flow-matching residuals (eq. 7). Base frame B: x forward, y left, z up.

std_msgs/Header header                         # stamp = t_k: time of the command used (robot Pi clock); frame_id = base_footprint
string model                                   # name of the model folder (gimbal_predictor/models/<name>)
float64 dt                                     # s, spacing of the horizon samples
uint32 horizon                                 # F
uint32 num_samples                             # M (1 for a deterministic model)
geometry_msgs/Twist command                    # u_k used: linear.x = v_cmd [m/s], angular.z = w_cmd [rad/s]
geometry_msgs/Twist initial_state              # at t_k: linear.x = v [m/s] (/odom), angular.z = w_z [rad/s] (IMU A, frame B)
float64[] angular_velocity                     # M*F*3, row-major (sample m, step j, axis xyz): sample m at t_k + (j+1)*dt, rad/s
float64 inference_time                         # s, wall time of the network call
