%% Task 4 - Fruit Classification with a Single-Layer Perceptron (3 neurons)
% Inputs:  x1 = weight [g], x2 = volume [cm^3]
% Outputs: 3 neurons, one per class (lemon, apple, grapefruit)
%          y_i = step( sum_j W(i,j)*x_j + b_i ),  step(x) = 1 if x > 0, else 0
% Targets: one-hot, e.g. lemon = [1; 0; 0]
% Needs:   Statistics and Machine Learning Toolbox (gmdistribution, random)
clear; clc; close all;
rng(1);                                    % fixed seed -> reproducible results
classNames = {'Lemon', 'Apple', 'Grapefruit'};

%% 1. Generate the input data (Gaussian mixture, 3 components)
%       weight [g]  volume [cm^3]
mu = [  120         115 ;                  % lemon      (dense, small)
        180         230 ;                  % apple      (light for its size)
        400         430 ];                 % grapefruit (large)

% Covariances: weight and volume are strongly correlated (rho = 0.95)
makeCov = @(sw, sv, rho) [sw^2, rho*sw*sv; rho*sw*sv, sv^2];
sigma = zeros(2,2,3);
sigma(:,:,1) = makeCov(12, 12, 0.95);      % lemon
sigma(:,:,2) = makeCov(20, 25, 0.95);      % apple
sigma(:,:,3) = makeCov(35, 40, 0.95);      % grapefruit

gm = gmdistribution(mu, sigma);            % equal mixing proportions
N  = 300;
[D, compIdx] = random(gm, N);              % D: N x 2 data, compIdx: class 1..3

I3 = eye(3);
T  = I3(:, compIdx);                       % 3 x N one-hot targets

%% 2. Split into training (70%) and test (30%) sets
idx    = randperm(N);
nTrain = round(0.7 * N);
trIdx  = idx(1:nTrain);
teIdx  = idx(nTrain+1:end);

%% 3. Normalize the inputs (mean/std of the training set only)
m = mean(D(trIdx,:));                      % 1 x 2
s = std(D(trIdx,:));                       % 1 x 2
X = ((D - m) ./ s)';                       % 2 x N, each column is one pattern

Xtr = X(:,trIdx);  Ttr = T(:,trIdx);  ctr = compIdx(trIdx);
Xte = X(:,teIdx);  Tte = T(:,teIdx);  cte = compIdx(teIdx);

%% 4. Initial weights and biases (slide 22)
W = [ 0.9003  -0.0280 ;
     -0.5377   0.7826 ;
      0.2137   0.5242 ];                   % 3 x 2: row i = weights of neuron i
b = [-0.0871; -0.9630; -0.6428];           % 3 x 1: one bias per neuron
W0 = W;  b0 = b;                           % keep initial values for the plot

eta = 0.1;
maxEpochs = 500;
errHist = zeros(maxEpochs, 1);
step = @(z) double(z > 0);                 % step activation

%% 5. Train: perceptron rule applied to every neuron in parallel
for epoch = 1:maxEpochs
    nErr = 0;
    for k = randperm(nTrain)               % shuffle the patterns every epoch
        x = Xtr(:,k);                      % 2 x 1 input
        y = step(W*x + b);                 % 3 x 1 output (all neurons at once)
        e = Ttr(:,k) - y;                  % 3 x 1 error (-1, 0 or +1 per neuron)

        if any(e)                          % update only if some neuron is wrong
            W = W + eta * e * x';          % each row i changes by eta*e_i*x'
            b = b + eta * e;
            nErr = nErr + 1;
        end
    end

    errHist(epoch) = nErr;
    if nErr == 0
        fprintf('Converged after %d epochs.\n', epoch);
        break;
    end
end
errHist = errHist(1:epoch);
if nErr > 0
    fprintf('Not fully separable: stopped after %d epochs (%d errors in last epoch).\n', ...
            maxEpochs, nErr);
end

%% 6. Evaluate
% With step outputs, a pattern can activate 0 or 2+ neurons. For the final
% class decision we pick the neuron with the largest net input (argmax).
[~, predTr] = max(W*Xtr + b, [], 1);
[~, predTe] = max(W*Xte + b, [], 1);
accTrain = mean(predTr(:) == ctr(:)) * 100;
accTest  = mean(predTe(:) == cte(:)) * 100;
fprintf('Training accuracy (argmax): %.1f %%\n', accTrain);
fprintf('Test accuracy (argmax):     %.1f %%\n', accTest);

% Strict check: the step outputs must be exactly the one-hot target,
% i.e. exactly one neuron fires and it is the right one.
Yte = step(W*Xte + b);
strictTest = mean(all(Yte == Tte, 1)) * 100;
nAmbig = sum(sum(Yte, 1) ~= 1);
fprintf('Test accuracy (strict one-hot): %.1f %%  (%d ambiguous test patterns)\n', ...
        strictTest, nAmbig);
disp('Final W ='); disp(W);
disp('Final b ='); disp(b');

% Confusion matrix on the test set (rows = true class, columns = predicted)
C = zeros(3);
for k = 1:numel(cte)
    C(cte(k), predTe(k)) = C(cte(k), predTe(k)) + 1;
end
disp('Test confusion matrix (rows = true, columns = predicted):');
disp(array2table(C, 'RowNames', classNames, 'VariableNames', classNames));

%% 7. Plot data, decision regions and the three neuron boundaries
figure; hold on; grid on;

% Decision regions (argmax over the three neurons) on a grid
[g1, g2] = meshgrid(linspace(min(D(:,1))-20, max(D(:,1))+20, 200), ...
                    linspace(min(D(:,2))-20, max(D(:,2))+20, 200));
Gn = [(g1(:) - m(1)) / s(1), (g2(:) - m(2)) / s(2)]';
[~, region] = max(W*Gn + b, [], 1);
% Explicit levels at 0.5/1.5/2.5/3.5 so that each class gets exactly one color
contourf(g1, g2, reshape(region, size(g1)), [0.5 1.5 2.5 3.5], ...
         'LineStyle', 'none', 'HandleVisibility', 'off');
colormap([1 1 0.75; 1 0.8 0.8; 1 0.9 0.75]);    % lemon, apple, grapefruit
caxis([0.5 3.5]);

% Training data = hollow markers, test data = filled markers
markers = {'o', '^', 's'};
colors  = {[0.8 0.7 0], [0.8 0 0], [1 0.5 0]};   % lemon, apple, grapefruit
isTrain = false(N,1);  isTrain(trIdx) = true;
for c = 1:3
    sel = compIdx == c & isTrain;
    plot(D(sel,1), D(sel,2), markers{c}, 'Color', colors{c}, 'LineWidth', 1.2);
end
for c = 1:3
    sel = compIdx == c & ~isTrain;
    plot(D(sel,1), D(sel,2), markers{c}, 'MarkerEdgeColor', 'k', ...
         'MarkerFaceColor', colors{c});
end

% Line of each neuron: W(i,1)*x1n + W(i,2)*x2n + b(i) = 0, back in original units
x1  = linspace(min(D(:,1))-20, max(D(:,1))+20, 100);
x1n = (x1 - m(1)) / s(1);
lineStyle = {'y-', 'r-', 'm-'};
for i = 1:3
    x2n = -(W(i,1)*x1n + b(i)) / W(i,2);
    plot(x1, m(2) + s(2)*x2n, lineStyle{i}, 'LineWidth', 2);
end

xlabel('Weight [g]'); ylabel('Volume [cm^3]');
xlim([min(g1(:)) max(g1(:))]); ylim([min(g2(:)) max(g2(:))]);
legend([strcat(classNames, ' (train)'), strcat(classNames, ' (test)'), ...
        strcat('Neuron: ', classNames)], 'Location', 'northwest');
title(sprintf('Fruit classification - test accuracy %.1f %%', accTest));

%% 8. Plot the learning curve
figure;
nEp = numel(errHist);
plot(1:nEp, errHist, 'o-', 'LineWidth', 1.5); grid on;
xlim([0.5, nEp + 0.5]);
xticks(unique(round(linspace(1, nEp, min(nEp, 10)))));   % integer epochs only
yticks(unique(round(linspace(0, max([errHist; 1]), min(max([errHist; 1]), 10) + 1))));
xlabel('Epoch'); ylabel('Training patterns with at least one wrong neuron');
title('Single-layer perceptron learning curve');