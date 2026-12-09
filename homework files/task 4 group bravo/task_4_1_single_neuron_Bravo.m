%% Task 1 - Perceptron, Algorithm 1 (Single Neuron)
% Learning rule:  w     = w + eta*(t - o)*x
%                 theta = theta - eta*(t - o)
% Activation:     signum (-1 / +1) see slide 4 ex 4
clear; clc; close all;

%% Data (slide 5)
%     T   U   V   X   Y   Z
X = [ 2   2   1  -1  -2  -1 ;     % x1
      0   2   3   0   0   2 ];    % x2
t = [-1  -1  -1   1   1   1];     % targets
names = {'T','U','V','X','Y','Z'};

%% Step 1: Initialization slide 3 ex 4
w     = [-1; 1];
theta = -1;
eta   = 0.5;
% Random alternative: w = 2*rand(2,1)-1; theta = 2*rand-1;

w0 = w; theta0 = theta;            % keep initial values for the plot
maxEpochs = 100;
P = size(X, 2);                    % number of patterns

%% Training
for epoch = 1:maxEpochs
    fprintf('--- Epoch %d ---\n', epoch);
    changed = false;

    for k = 1:P
        % Step 2: choose an input/output pattern
        x = X(:,k);

        % Step 3: compute the actual output
        net = w' * x - theta;
        o = sign(net);
        if o == 0, o = 1; end      % avoid sign(0) = 0

        % Step 4: adjust the weights if misclassified
        if o ~= t(k)
            w     = w + eta * (t(k) - o) * x;
            theta = theta - eta * (t(k) - o);
            changed = true;
            fprintf('%s: o = %2d ~= t = %2d  -> w = [%g, %g], theta = %g\n', ...
                    names{k}, o, t(k), w(1), w(2), theta);
        else
            fprintf('%s: o = %2d  = t = %2d  (no change)\n', names{k}, o, t(k));
        end
    end

    % Step 5: stop when full epoch passes without weight change
    if ~changed
        fprintf('\nConverged after %d epochs.\n', epoch);
        break;
    end
end

fprintf('Final weights: w = [%g, %g], theta = %g\n', w(1), w(2), theta);

%% Plot: data + initial and final decision boundary
figure; hold on; grid on; axis equal;
plot(X(1,t==-1), X(2,t==-1), 'bo', 'MarkerSize', 10, 'LineWidth', 2);
plot(X(1,t== 1), X(2,t== 1), 'r+', 'MarkerSize', 10, 'LineWidth', 2);
text(X(1,:)+0.15, X(2,:)+0.15, names);

x1 = linspace(-3, 3, 100);
% Boundary: w1*x1 + w2*x2 - theta = 0  ->  x2 = (theta - w1*x1)/w2
plot(x1, (theta0 - w0(1)*x1) / w0(2), 'k--', 'LineWidth', 1.5);
if w(2) ~= 0
    plot(x1, (theta - w(1)*x1) / w(2), 'g-', 'LineWidth', 2);
else
    xline(theta / w(1), 'g-', 'LineWidth', 2);   % vertical line
end

xlabel('x_1'); ylabel('x_2'); ylim([-8 8]);
legend('Target -1', 'Target +1', 'Initial boundary', 'Final boundary', 'Location', 'best');
title('Perceptron Algorithm 1: moving decision boundary');