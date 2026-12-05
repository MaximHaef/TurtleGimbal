clear; clc; close all;
%% Create an Arduino object with the necessary add-ons.
a = arduino('COM5', 'Uno', 'Libraries', {'Ultrasonic'});

%% Create an ultrasonic sensor object with trigger pin D13 and echo pin D12.
sensor1 = ultrasonic(a, 'D13', 'D12');
sensor2 = ultrasonic(a, 'D11', 'D10');
sensor3 = ultrasonic(a, 'D9', 'D8');
sensor4 = ultrasonic(a, 'D7', 'D6');
sensor5 = ultrasonic(a, 'D5', 'D4');
sensor6 = ultrasonic(a, 'D3', 'D2');

%create data list
data_list=[];

%%start
for i=1:10

data_list(i,:) = [readDistance(sensor1), readDistance(sensor2), readDistance(sensor3), readDistance(sensor4), readDistance(sensor5), readDistance(sensor6)];
pause(0.1);

end

disp(data_list*100);

%%end
