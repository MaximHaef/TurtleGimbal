%% Get Started with the TurtleBot Support Package
%% Introduction
% This example demonstrates how to interface with the TurtleBot(R) robot. You
% can acquire sensor data from the robot's sensors and send commands to
% control the robot's motion.
%
% All functionality works either with a simulated robot in Gazebo or with a
% physical TurtleBot.
%
% * If you are using a real TurtleBot, follow the hardware
% setup steps in
% <docid:ros_ug.mw_c9b2d3c3-0e9c-4222-8294-1453212e9813>.
% * Alternatively, you can download a virtual machine image that already has
% ROS and Gazebo installed. This virtual machine is based on Ubuntu(R) Linux(R) and is
% pre-configured to support this example. Follow the setup steps in
% <docid:ros_ug.mw_9c45a664-ab3d-48a5-a65a-52913b8532b5>, and launch
% the |Gazebo TurtleBot World| to access a simulated TurtleBot.

% Copyright 2015-2020 The MathWorks, Inc.

%% Connect to the TurtleBot
% Connect to the robot by replacing the sample IP address (192.168.1.1)
% with the IP address of the TurtleBot.
%
  ipaddress = '192.168.50.226'
%
%%
ipaddress = '192.168.50.226'
tbot = turtlebot(ipaddress)
setVelocity(tbot, 0.1, 'Time', 4);
resetOdometry(tbot)
setVelocity(tbot, -0.1, 'Time', 4);
resetOdometry(tbot)
setVelocity(tbot, 0.1, 0.3, 'Time', 4);
resetOdometry(tbot)
setVelocity(tbot, 0.1, -0.3,  'Time', 4);
resetOdometry(tbot)
clear tbot
%%
% <<tbot_object.png>>
%
% This call creates a |turtlebot| object that can be used to retrieve
% sensor data and for controlling the robot's motion.
%
%% Get Sensor Data
% Get the position and orientation of the robot from its odometry sensor.
%%
pose = getOdometry(tbot)
%%
% <<tbot_first_pose.png>>
%
% Every TurtleBot sensor or control command is represented by a capability
% property in the |turtlebot| class. For example, the |Odometry| property
% contains information about the robot's odometry sensor.
%%
tbot.Odometry
%%
% <<tbot_odometry_prop.png>>
%
% Each capability property has two fields. The |TopicName| field shows the ROS
% topic used to receive sensor data or send control commands. The |Active| field
% allows you to explicitly enable or disable the data stream.
%
% Explicitly enable the color image subscriber. Note that for convenience,
% the color image subscriber is enabled automatically when you first call |getColorImage|.
%%
% tbot.ColorImage.Active = true;
%%
% The same behavior applies to all functions starting with |get|. Each
% capability property has an associated |getPROP| or |setPROP| function,
% where |PROP| refers to the property name.
%
% Get a color image from the TurtleBot camera and display it. The
% |getColorImage| function waits for up to 5 seconds for a new image.
%%
colorImg = getColorImage(tbot);
figure;
imshow(colorImg);
%%
% <<tbot_color_image.png>>
%
% You can change the maximum time that the function should wait for a color
% image by specifying an optional timeout value (in seconds). Wait
% for up to 10 seconds for a new image.
%%
colorImg = getColorImage(tbot, 20);
%%
% Disable the color image subscriber. This can be useful if you want to save
% network bandwidth or process sensor data offline.
%%
tbot.ColorImage.Active = false;
%% Control Robot Motion
% You can also send commands to control the robot's motion. Move the robot
% forward at a speed of 0.3 meters per second.
%%
setVelocity(tbot, 0.1);
%%
% Now wait until the robot finishes moving and then get a
% new odometry reading.
%%
pause(1)
pose = getOdometry(tbot)
%%
% <<tbot_second_pose.png>>
%
% You can reset the odometry and then try the movement again.
% |resetOdometry| sets the robot position and robot orientation to [0,
% 0, 0] respectively.
%
% When you move the robot forward, you can expect only the X position value
% to change, whereas the Y and Z values should be close to 0.
%%
resetOdometry(tbot)
setVelocity(tbot, 0.3);
pause(1)
pose = getOdometry(tbot)
%%
% <<tbot_third_pose.png>>
%
% You will notice that |setVelocity| only sends a single command to the
% robot and it stops moving fairly quickly. To command the TurtleBot to
% continue a motion for a specified time period, you can use an alternative
% syntax.
%
% Move the robot in a circular motion for 5 seconds.
%%
setVelocity(tbot, 0.3, 0.1, 'Time', 5);
%%
% At the end of the elapsed time, a velocity of 0 is sent to the robot.
% Get a point cloud from the robot's depth sensor to verify where the robot is.
%%
[pcloud, pcloudmsg] = getPointCloud(tbot);
figure;
scatter3(pcloudmsg)
%%
% <<tbot_pcloud.png>>
%
% The second return argument of the |getPointCloud| function is optional
% and gives you access to the received ROS message. See <docid:ros_ug.mw_f993bbbe-25de-434f-bfd0-e5243256b23c> for more information.
% All other functions starting with |get| also return the ROS message as a
% second, optional output.

%% Disconnect from the Robot
% Disconnect from the robot by clearing the |tbot| variable from
% the workspace.
%
   clear tbot
%%

% displayEndOfDemoMessage(mfilename)
