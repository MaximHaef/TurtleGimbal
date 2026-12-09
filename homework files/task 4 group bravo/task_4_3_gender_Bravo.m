%% Task 3 - Gender Classification with a Single Perceptron
% Inputs:  h = hair length [cm], v = voice frequency [Hz]
% Output:  y = signum(w1*h + w2*v + w0)  ->  +1 = male, -1 = female
% Data:    generated from a two-component Gaussian mixture (gmdistribution)
% Needs:   Statistics and Machine Learning Toolbox (gmdistribution, random)
clear; clc; close all;
rng(1);                                  % fixed seed -> reproducible results

%% 1. Generate the input data (Gaussian mixture distribution)
% Component 1 = male, component 2 = female
%       h [cm]  v [Hz]
mu = [  5      120 ;                     % male mean
       30      210 ];                    % female mean

sigma = zeros(2,2,2);                    % one 2x2 covariance per component
sigma(:,:,1) = [ 3^2   0 ;  0  20^2 ];   % male:   std h = 3 cm,  std v = 20 Hz
sigma(:,:,2) = [10^2   0 ;  0  25^2 ];   % female: std h = 10 cm, std v = 25 Hz

gm = gmdistribution(mu, sigma);          % equal mixing proportions by default

N = 200;                                 % total number of samples
[Y, compIdx] = random(gm, N);            % Y: N x 2 data, compIdx: component used

h = max(Y(:,1), 0);                      % hair length cannot be negative
v = Y(:,2);
t = ones(N,1);                           % target +1 = male (component 1)
t(compIdx == 2) = -1;                    % target -1 = female (component 2)



%% 2. training (70%) test (30%) 
idx    = randperm(N);
nTrain = round(0.7 * N);
trIdx  = idx(1:nTrain);
teIdx  = idx(nTrain+1:end);

%% 3. Normalize the inputs

% Use the mean/std of the TRAINING set only, then apply them to both sets.
m_h = mean(h(trIdx));  s_h = std(h(trIdx));
m_v = mean(v(trIdx));  s_v = std(v(trIdx));
Xn  = [(h - m_h)/s_h, (v - m_v)/s_v]';   % 2 x N, each column is one pattern

Xtr = Xn(:,trIdx);  ttr = t(trIdx);
Xte = Xn(:,teIdx);  tte = t(teIdx);

%% 4. Initialize weights and bias (Step 1)
w   = 2*rand(2,1) - 1;                   % w1, w2 in [-1, 1]
w0  = 2*rand - 1;                        % bias, w0 = -theta
eta = 0.1;                               % learning rate (0 < eta < 1)
maxEpochs = 100;
errHist = zeros(maxEpochs, 1);           % misclassifications per epoch

%% 5. Train with Algorithm 1 (Steps 2-5)
for epoch = 1:maxEpochs
    order = randperm(nTrain);            % shuffle the patterns every epoch
    nErr  = 0;

    for k = order
        x = Xtr(:,k);                    % Step 2: choose a pattern
        o = sign(w' * x + w0);           % Step 3: compute the output
        if o == 0, o = 1; end

        if o ~= ttr(k)                   % Step 4: update if misclassified
            w  = w  + eta * (ttr(k) - o) * x;
            w0 = w0 + eta * (ttr(k) - o);  % bias = -theta, so the sign flips
            nErr = nErr + 1;
        end
    end

    errHist(epoch) = nErr;
    if nErr == 0                         % Step 5: stop when nothing changes
        fprintf('Converged after %d epochs.\n', epoch);
        break;
    end
end
errHist = errHist(1:epoch);
if nErr > 0
    fprintf('Not fully separable: stopped after %d epochs (%d errors in last epoch).\n', ...
            maxEpochs, nErr);
end

%% 6. Evaluate on training and test sets
predict = @(X) sign(w' * X + w0);
accTrain = mean(predict(Xtr)' == ttr) * 100;
accTest  = mean(predict(Xte)' == tte) * 100;
fprintf('Training accuracy: %.1f %%\n', accTrain);
fprintf('Test accuracy:     %.1f %%\n', accTest);
fprintf('Weights (normalized inputs): w1 = %.3f, w2 = %.3f, w0 = %.3f\n', w(1), w(2), w0);

%% 7. Plot data and decision boundary (in original units)
figure; hold on; grid on;
plot(h(t== 1 & ismember((1:N)', trIdx)), v(t== 1 & ismember((1:N)', trIdx)), 'bs');
plot(h(t==-1 & ismember((1:N)', trIdx)), v(t==-1 & ismember((1:N)', trIdx)), 'ro');
plot(h(t== 1 & ismember((1:N)', teIdx)), v(t== 1 & ismember((1:N)', teIdx)), 'bs', 'MarkerFaceColor', 'b');
plot(h(t==-1 & ismember((1:N)', teIdx)), v(t==-1 & ismember((1:N)', teIdx)), 'ro', 'MarkerFaceColor', 'r');

% Boundary: w1*hn + w2*vn + w0 = 0 with hn = (h-m_h)/s_h, vn = (v-m_v)/s_v
hLine  = linspace(min(h), max(h), 100);
hnLine = (hLine - m_h) / s_h;
vnLine = -(w(1)*hnLine + w0) / w(2);
vLine  = m_v + s_v * vnLine;             % back to Hz
plot(hLine, vLine, 'k-', 'LineWidth', 2);

xlabel('Hair length h [cm]'); ylabel('Voice frequency v [Hz]');
legend('Male (train)', 'Female (train)', 'Male (test)', 'Female (test)', ...
       'Decision boundary', 'Location', 'best');
title(sprintf('Gender classification - test accuracy %.1f %%', accTest));
ylim([min(v)-10, max(v)+10]);

%% 8. Plot the learning curve
figure;
plot(1:numel(errHist), errHist, 'o-', 'LineWidth', 1.5); grid on;
xlabel('Epoch'); ylabel('Misclassified training patterns');
title('Perceptron learning curve');