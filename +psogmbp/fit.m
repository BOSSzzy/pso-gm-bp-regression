function [model, info] = fit(X, y, options)
%FIT Train a PSO-GM-BP model for ordered, positive target data.
%   [MODEL, INFO] = psogmbp.fit(X, Y, OPTIONS) fits a PSO-optimized
%   GM(1,1) trend and a PSO-initialized BP network for the residuals.

if nargin < 3
    options = struct();
end
validateInputs(X, y);
y = y(:);
options = completeOptions(options);

sampleCount = size(X, 1);
fitCount = floor(sampleCount * (1 - options.ValidationFraction));
if fitCount < 4 || sampleCount - fitCount < 2
    error('psogmbp:InvalidInput', ...
        'The validation split must leave at least four fit rows and two validation rows.');
end
if options.GMWindow >= fitCount
    error('psogmbp:InvalidOptions', ...
        'GMWindow must be smaller than the chronological fit block.');
end

previousRng = rng;
restoreRng = onCleanup(@() rng(previousRng));
rng(options.Seed, 'twister');

gmObjective = @(lambda) gmValidationRmse(y, fitCount, options.GMWindow, lambda(1));
[bestLambda, gmCurve] = runPso(gmObjective, 0, 1, options);
gm = fitGm(y(end - options.GMWindow + 1:end), bestLambda(1));
allResidualRows = options.GMWindow + 1:sampleCount;
allTrend = rollingTrend(y, options.GMWindow, bestLambda(1));
residualCount = min(options.ResidualWindow, numel(allResidualRows));
residualRows = allResidualRows(end - residualCount + 1:end);
trend = allTrend(end - residualCount + 1:end);
residual = y(residualRows) - trend;

[normalizedX, inputSettings] = mapminmax(X(residualRows, :)', 0, 1);
[normalizedResidual, residualSettings] = mapminmax(residual', -1, 1);
bpFitCount = floor(residualCount * (1 - options.ValidationFraction));

weightCount = options.HiddenSize * size(X, 2) + ...
    options.HiddenSize + options.HiddenSize + 1;
lower = -options.WeightLimit * ones(1, weightCount);
upper = options.WeightLimit * ones(1, weightCount);
bpObjective = @(weights) bpRmse(weights, normalizedX(:, 1:bpFitCount), ...
    normalizedResidual(:, 1:bpFitCount), options.HiddenSize);
[bestWeights, bpCurve] = runPso(bpObjective, lower, upper, options);

network = feedforwardnet(options.HiddenSize, 'trainlm');
network.layers{1}.transferFcn = 'tansig';
network.layers{2}.transferFcn = 'purelin';
network = configure(network, normalizedX, normalizedResidual);
network = applyWeights(network, bestWeights, size(X, 2), options.HiddenSize);
network.divideFcn = 'divideind';
network.divideParam.trainInd = 1:bpFitCount;
network.divideParam.valInd = bpFitCount + 1:numel(residualRows);
network.divideParam.testInd = [];
network.trainParam.epochs = options.Epochs;
network.trainParam.goal = options.Goal;
network.trainParam.max_fail = options.MaxFail;
network.trainParam.showWindow = options.ShowWindow;
network.trainParam.showCommandLine = false;
[network, trainingRecord] = train(network, normalizedX, normalizedResidual);

normalizedTrainingX = mapminmax('apply', X(allResidualRows, :)', inputSettings);
normalizedTrainingResidual = network(normalizedTrainingX);
trainingResidual = mapminmax('reverse', normalizedTrainingResidual, residualSettings)';
trainingResult = table(allTrend, trainingResidual, allTrend + trainingResidual, ...
    'VariableNames', {'Trend', 'Residual', 'Prediction'});

model = struct( ...
    'Version', 1, ...
    'FeatureCount', size(X, 2), ...
    'TrainingLength', sampleCount, ...
    'GM', gm, ...
    'InputSettings', inputSettings, ...
    'ResidualSettings', residualSettings, ...
    'Network', network, ...
    'Options', options);

info = struct( ...
    'BestLambda', bestLambda(1), ...
    'GMValidationRMSE', gmObjective(bestLambda), ...
    'GMConvergence', gmCurve, ...
    'BPConvergence', bpCurve, ...
    'ValidationRows', residualRows(bpFitCount + 1:end), ...
    'ResidualRows', residualRows, ...
    'TrainingRows', allResidualRows, ...
    'TrainingResult', trainingResult, ...
    'TrainingRecord', trainingRecord);
clear restoreRng
end

function validateInputs(X, y)
if ~isnumeric(X) || ~isreal(X) || ~ismatrix(X) || isempty(X) || ...
        any(~isfinite(X(:)))
    error('psogmbp:InvalidInput', 'X must be a nonempty, finite, real numeric matrix.');
end
if ~isnumeric(y) || ~isreal(y) || ~isvector(y) || ...
        any(~isfinite(y(:))) || any(y(:) <= 0)
    error('psogmbp:InvalidInput', 'y must be a finite, positive, real numeric vector.');
end
if size(X, 1) ~= numel(y)
    error('psogmbp:InvalidInput', 'X and y must contain the same number of rows.');
end
if size(X, 1) < 10
    error('psogmbp:InvalidInput', 'At least ten ordered observations are required.');
end
end

function options = completeOptions(options)
defaults = struct( ...
    'Seed', 42, ...
    'ValidationFraction', 0.2, ...
    'GMWindow', 6, ...
    'ResidualWindow', 8, ...
    'HiddenSize', 5, ...
    'SwarmSize', 20, ...
    'MaxIterations', 50, ...
    'Inertia', 0.8, ...
    'Cognitive', 1.49445, ...
    'Social', 1.49445, ...
    'WeightLimit', 1, ...
    'Epochs', 1000, ...
    'Goal', 1e-6, ...
    'MaxFail', 6, ...
    'ShowWindow', false);
if ~isstruct(options) || ~isscalar(options)
    error('psogmbp:InvalidOptions', 'options must be a scalar struct.');
end
names = fieldnames(options);
for i = 1:numel(names)
    if ~isfield(defaults, names{i})
        error('psogmbp:InvalidOptions', 'Unknown option: %s.', names{i});
    end
    defaults.(names{i}) = options.(names{i});
end
options = defaults;

mustBeIntegerScalar(options.Seed, 'Seed', 0);
mustBeScalarInRange(options.ValidationFraction, 'ValidationFraction', 0, 1, false);
mustBeIntegerScalar(options.GMWindow, 'GMWindow', 4);
mustBeIntegerScalar(options.ResidualWindow, 'ResidualWindow', 6);
mustBeIntegerScalar(options.HiddenSize, 'HiddenSize', 1);
mustBeIntegerScalar(options.SwarmSize, 'SwarmSize', 2);
mustBeIntegerScalar(options.MaxIterations, 'MaxIterations', 1);
mustBeScalarInRange(options.Inertia, 'Inertia', 0, Inf, true);
mustBeScalarInRange(options.Cognitive, 'Cognitive', 0, Inf, true);
mustBeScalarInRange(options.Social, 'Social', 0, Inf, true);
mustBeScalarInRange(options.WeightLimit, 'WeightLimit', 0, Inf, false);
mustBeIntegerScalar(options.Epochs, 'Epochs', 1);
mustBeScalarInRange(options.Goal, 'Goal', 0, Inf, true);
mustBeIntegerScalar(options.MaxFail, 'MaxFail', 1);
if ~islogical(options.ShowWindow) || ~isscalar(options.ShowWindow)
    error('psogmbp:InvalidOptions', 'ShowWindow must be a logical scalar.');
end
end

function mustBeIntegerScalar(value, name, minimum)
if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) || ...
        ~isfinite(value) || value ~= fix(value) || value < minimum
    error('psogmbp:InvalidOptions', '%s must be an integer greater than or equal to %g.', ...
        name, minimum);
end
end

function mustBeScalarInRange(value, name, lower, upper, inclusiveLower)
validLower = value >= lower;
if ~inclusiveLower
    validLower = value > lower;
end
if ~isnumeric(value) || ~isreal(value) || ~isscalar(value) || ...
        ~isfinite(value) || ~validLower || value >= upper
    error('psogmbp:InvalidOptions', '%s is outside its valid range.', name);
end
end

function score = gmValidationRmse(y, fitCount, window, lambda)
try
    prediction = zeros(numel(y) - fitCount, 1);
    for k = fitCount + 1:numel(y)
        gm = fitGm(y(k - window:k - 1), lambda);
        values = gmSequence(gm, window + 1);
        prediction(k - fitCount) = values(end);
    end
    errorValues = prediction - y(fitCount + 1:end);
    score = sqrt(mean(errorValues .^ 2));
    if ~isfinite(score)
        score = realmax;
    end
catch
    score = realmax;
end
end

function trend = rollingTrend(y, window, lambda)
trend = zeros(numel(y) - window, 1);
for k = window + 1:numel(y)
    gm = fitGm(y(k - window:k - 1), lambda);
    values = gmSequence(gm, window + 1);
    trend(k - window) = values(end);
end
end

function gm = fitGm(y, lambda)
accumulated = cumsum(y);
background = lambda * accumulated(2:end) + ...
    (1 - lambda) * accumulated(1:end-1);
coefficients = [-background, ones(numel(y) - 1, 1)] \ y(2:end);
gm = struct('FirstValue', y(1), 'a', coefficients(1), ...
    'b', coefficients(2), 'Lambda', lambda, 'SampleCount', numel(y));
end

function score = bpRmse(weights, X, target, hiddenSize)
inputCount = size(X, 1);
cursor = hiddenSize * inputCount;
w1 = reshape(weights(1:cursor), hiddenSize, inputCount);
b1 = weights(cursor + (1:hiddenSize))';
cursor = cursor + hiddenSize;
w2 = reshape(weights(cursor + (1:hiddenSize)), 1, hiddenSize);
b2 = weights(end);
prediction = w2 * tansig(w1 * X + b1) + b2;
score = sqrt(mean((prediction - target) .^ 2));
end

function network = applyWeights(network, weights, inputCount, hiddenSize)
cursor = hiddenSize * inputCount;
network.IW{1, 1} = reshape(weights(1:cursor), hiddenSize, inputCount);
network.b{1} = weights(cursor + (1:hiddenSize))';
cursor = cursor + hiddenSize;
network.LW{2, 1} = reshape(weights(cursor + (1:hiddenSize)), 1, hiddenSize);
network.b{2} = weights(end);
end

function [bestPosition, convergence] = runPso(objective, lower, upper, options)
lower = lower(:)';
upper = upper(:)';
span = upper - lower;
dimension = numel(lower);
population = repmat(lower, options.SwarmSize, 1) + ...
    rand(options.SwarmSize, dimension) .* repmat(span, options.SwarmSize, 1);
population(1, :) = lower;
population(2, :) = upper;
velocity = (2 * rand(options.SwarmSize, dimension) - 1) .* ...
    repmat(span, options.SwarmSize, 1);
fitness = evaluatePopulation(objective, population);
personalBest = population;
personalFitness = fitness;
[bestFitness, index] = min(fitness);
bestPosition = population(index, :);
convergence = zeros(options.MaxIterations, 1);

for iteration = 1:options.MaxIterations
    velocity = options.Inertia * velocity + ...
        options.Cognitive * rand(options.SwarmSize, dimension) .* (personalBest - population) + ...
        options.Social * rand(options.SwarmSize, dimension) .* (bestPosition - population);
    velocity = max(min(velocity, repmat(span, options.SwarmSize, 1)), ...
        -repmat(span, options.SwarmSize, 1));
    population = max(min(population + velocity, ...
        repmat(upper, options.SwarmSize, 1)), repmat(lower, options.SwarmSize, 1));
    fitness = evaluatePopulation(objective, population);
    improved = fitness < personalFitness;
    personalBest(improved, :) = population(improved, :);
    personalFitness(improved) = fitness(improved);
    [candidateFitness, index] = min(personalFitness);
    if candidateFitness < bestFitness
        bestFitness = candidateFitness;
        bestPosition = personalBest(index, :);
    end
    convergence(iteration) = bestFitness;
end
end

function fitness = evaluatePopulation(objective, population)
fitness = zeros(size(population, 1), 1);
for i = 1:size(population, 1)
    try
        fitness(i) = objective(population(i, :));
        if ~isscalar(fitness(i)) || ~isfinite(fitness(i))
            fitness(i) = realmax;
        end
    catch
        fitness(i) = realmax;
    end
end
end
