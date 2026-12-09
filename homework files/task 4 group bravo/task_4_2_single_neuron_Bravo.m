%% Task 2 - Perceptron, Algorithm 2 (Single Neuron)
% Learning rule (slide 12), applied only when a pattern is misclassified:
%  w = w + eta*t*x,  theta = theta - eta*t
% Activation: signum (-1 / +1)
clear; clc; close all;

%% Data (slide 13)
%     T   U   V   X   Y   Z
X = [ 2   2   1  -1  -2  -1 ;     % x1
    0   2   3   0   0   2 ];    % x2
t = [-1  -1  -1   1   1   1];     % targets
names = {'T','U','V','X','Y','Z'};

%% Step 1: Initialization 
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

        % Step 4: adjust the weights if the pattern is misclassified
        if o > 0 && t(k) < 0               % output too high
            w     = w - eta * x;
            theta = theta + eta;           % = theta - eta*t(k)
            changed = true;
        elseif o < 0 && t(k) > 0           % output too low
            w     = w + eta * x;
            theta = theta - eta;           % = theta - eta*t(k)
            changed = true;
        end                                % classified correctly: no change

        if o ~= t(k)
            fprintf('%s: o = %2d ~= t = %2d  -> w = [%g, %g], theta = %g\n', ...
                names{k}, o, t(k), w(1), w(2), theta);
        else
            fprintf('%s: o = %2d  = t = %2d  (no change)\n', names{k}, o, t(k));
        end
    end

    % Step 5: stop when a full epoch passes without any weight change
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

x1 = linspace(-4, 4, 100);
% Boundary: w1*x1 + w2*x2 - theta = 0  ->  x2 = (theta - w1*x1)/w2
plot(x1, (theta0 - w0(1)*x1) / w0(2), 'k--', 'LineWidth', 1.5);
if w(2) ~= 0
    plot(x1, (theta - w(1)*x1) / w(2), 'g-', 'LineWidth', 2);
else
    xline(theta / w(1), 'g-', 'LineWidth', 2);   % w2 = 0 -> vertical line
end

xlabel('x_1'); ylabel('x_2'); ylim([-5 4]);
legend('Target -1', 'Target +1', 'Initial boundary', 'Final boundary', 'Location', 'best');
title('Perceptron Algorithm 2: moving decision boundary');