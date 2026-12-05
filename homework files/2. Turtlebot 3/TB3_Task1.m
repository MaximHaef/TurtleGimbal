%% 
%% TurtleBot 3 (Burger) - Task 1: Forward Kinematic Model
% Forward -> Right Turn -> Left Turn -> Backward
% Total = 160 timestamps, each motion = 40 timestamps
%
% Design = where the robot SHOULD be (computed with the forward kinematic model)
% Actual = where the robot reports it IS (TurtleBot odometry)
%
% On the robot first:  roslaunch turtlebot3_bringup turtlebot3_robot.launch
clear; clc; close all;

%% 1. Connect
ipaddress = '10.42.0.185';        % TurtleBot 3 IP
rosshutdown;
rosinit(ipaddress, 11311);
% If no odometry arrives: rosinit(ipaddress, 11311, 'NodeHost', '10.42.0.xx') (this laptop's IP)
[velPub, velMsg] = rospublisher('/cmd_vel', 'geometry_msgs/Twist', 'DataFormat', 'struct');
odomSub = rossubscriber('/odom', 'nav_msgs/Odometry', 'DataFormat', 'struct');
receive(odomSub, 5);
pause(1);

%% 2. Robot parameters (TurtleBot 3 Burger)
r = 0.033;      % wheel radius (m)
L = 0.160;      % distance between the two wheels (m)

%% 3. Motion plan (wheel speeds, rad/s)  - Burger max speed 0.22 m/s
%            left   right
wheelCmd = [  5      5  ;    % 1. Forward
              3      1  ;    % 2. Right turn  (left wheel faster)
              1.5    3.5;    % 3. Left turn   (right wheel faster)
             -3     -3  ];   % 4. Backward
motionName = {'Forward', 'Right Turn', 'Left Turn', 'Backward'};

stepsPerMotion = 40;
totalSteps = 160;
dt = 0.1;                     % 1 timestamp = 0.1 s  -> each motion = 4 s
rate = rateControl(1/dt);     % makes the loop run at 10 Hz

%% 4. Prepare data storage
tData    = zeros(1, totalSteps);
xAct     = zeros(1, totalSteps);   % actual (odometry)
yAct     = zeros(1, totalSteps);
thetaAct = zeros(1, totalSteps);   % rad
xDes     = zeros(1, totalSteps);   % design (kinematic model)
yDes     = zeros(1, totalSteps);
thetaDes = zeros(1, totalSteps);   % rad

% Starting pose (both Design and Actual start here)
odom = getOdometryTB3(odomSub);
x0 = odom.Position(1);
y0 = odom.Position(2);
theta0 = odom.Orientation(1);
xD = x0;  yD = y0;  thD = theta0;

%% 5. Run the robot: 160 timestamps
startTime = tic;
lastTime = 0;

for i = 1:totalSteps
    motion = ceil(i / stepsPerMotion);
    wL = wheelCmd(motion, 1);
    wR = wheelCmd(motion, 2);

    % Forward kinematics: wheel speeds -> robot speeds
    v = r * (wR + wL) / 2;      % linear speed  (m/s)
    w = r * (wR - wL) / L;      % angular speed (rad/s)

    setVelocityTB3(velPub, velMsg, v, w);
    waitfor(rate);

    % Actual pose (odometry)
    odom = getOdometryTB3(odomSub);
    xAct(i)     = odom.Position(1);
    yAct(i)     = odom.Position(2);
    thetaAct(i) = odom.Orientation(1);

    % Design pose (kinematic model)
    nowTime = toc(startTime);
    dtReal = nowTime - lastTime;
    lastTime = nowTime;
    xD  = xD  + v * cos(thD) * dtReal;
    yD  = yD  + v * sin(thD) * dtReal;
    thD = thD + w * dtReal;
    xDes(i) = xD;  yDes(i) = yD;  thetaDes(i) = thD;

    tData(i) = i;
    if mod(i, stepsPerMotion) == 1
        fprintf('Step %3d: %s\n', i, motionName{motion});
    end
end

%% 6. Stop robot
setVelocityTB3(velPub, velMsg, 0, 0);

%% 7. Final pose (Task 1.2)
thetaActDeg = thetaAct * 180 / pi;
thetaDesDeg = atan2(sin(thetaDes), cos(thetaDes)) * 180 / pi;

fprintf('\nRobot Position Result (TurtleBot 3)\n');
fprintf('=================================\n');
fprintf('Start  Pose  : X = %7.4f m, Y = %7.4f m, Theta = %7.2f deg\n', x0, y0, theta0*180/pi);
fprintf('Final  Design: X = %7.4f m, Y = %7.4f m, Theta = %7.2f deg\n', xDes(end), yDes(end), thetaDesDeg(end));
fprintf('Final  Actual: X = %7.4f m, Y = %7.4f m, Theta = %7.2f deg\n', xAct(end), yAct(end), thetaActDeg(end));
fprintf('=================================\n');

%% 8. Plot (Task 1.3) - Position x vs. y
figure;
plot(xDes, yDes, 'b-', 'LineWidth', 2); hold on;
plot(xAct, yAct, 'r--', 'LineWidth', 2);
plot(x0, y0, 'go', 'MarkerSize', 10, 'LineWidth', 2);
plot(xAct(end), yAct(end), 'r*', 'MarkerSize', 12, 'LineWidth', 2);
plot(xDes(end), yDes(end), 'b*', 'MarkerSize', 12, 'LineWidth', 2);
xlabel('X Position (m)'); ylabel('Y Position (m)');
title('TurtleBot 3 Trajectory: Design vs Actual');
legend('Design', 'Actual', 'Start', 'Actual End', 'Design End', 'Location', 'best');
grid on; axis equal; hold off;
saveas(gcf, 'task1_turtlebot3_trajectory.png');

%% 9. Plot (Task 1.3) - Heading angle vs. t
figure;
plot(tData, thetaDesDeg, 'b-', 'LineWidth', 2); hold on;
plot(tData, thetaActDeg, 'r--', 'LineWidth', 2);
xline(40.5, 'k:'); xline(80.5, 'k:'); xline(120.5, 'k:');
xlabel('Time (timestamp)'); ylabel('Heading Angle (degree)');
title('TurtleBot 3 Heading Angle: Design vs Actual');
legend('Design', 'Actual', 'Location', 'best');
grid on; hold off;
saveas(gcf, 'task1_turtlebot3_heading.png');

%% 10. Save data
dataTable = table(tData', xDes', yDes', thetaDesDeg', xAct', yAct', thetaActDeg', ...
    'VariableNames', {'timestamp', 'x_design', 'y_design', 'theta_design_deg', ...
                      'x_actual', 'y_actual', 'theta_actual_deg'});
writetable(dataTable, 'task1_turtlebot3_data.csv');
disp('Done! Figures and data saved.');
rosshutdown;

%% ---------------- helpers ----------------
function setVelocityTB3(pub, msg, v, w)
msg.Linear.X  = v;
msg.Angular.Z = w;
send(pub, msg);
end

function odom = getOdometryTB3(sub)
% same format as getOdometry(tbot): Position = [x y z], Orientation = [yaw pitch roll]
m = sub.LatestMessage;
q = m.Pose.Pose.Orientation;
yaw = atan2(2*(q.W*q.Z + q.X*q.Y), 1 - 2*(q.Y^2 + q.Z^2));
odom.Position    = [m.Pose.Pose.Position.X, m.Pose.Pose.Position.Y, m.Pose.Pose.Position.Z];
odom.Orientation = [yaw, 0, 0];
end