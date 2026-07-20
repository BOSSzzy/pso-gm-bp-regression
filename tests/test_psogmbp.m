function tests = test_psogmbp
tests = functiontests(localfunctions);
end

function setupOnce(~)
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root)
end

function testExponentialTrendAndOutputContract(testCase)
step = (1:24)';
X = [sin(step / 3), cos(step / 5)];
y = 4 * exp(0.03 * (step - 1));
options = fastOptions();

[model, info] = psogmbp.fit(X(1:20, :), y(1:20), options);
result = psogmbp.predict(model, X(21:end, :));

verifyLessThan(testCase, info.GMValidationRMSE, 2e-2)
verifySize(testCase, result, [4, 3])
verifyEqual(testCase, result.Prediction, result.Trend + result.Residual, 'AbsTol', 1e-12)
verifyTrue(testCase, all(isfinite(result{:, :}), 'all'))
verifyEqual(testCase, info.TrainingResult.Prediction, ...
    info.TrainingResult.Trend + info.TrainingResult.Residual, 'AbsTol', 1e-12)
verifyTrue(testCase, all(isfinite(info.TrainingResult{:, :}), 'all'))
end

function testFixedSeedIsRepeatable(testCase)
step = (1:22)';
X = [sin(step / 4), step / max(step)];
y = 8 * exp(0.02 * step) + 0.15 * sin(step / 4);
options = fastOptions();

[model1, ~] = psogmbp.fit(X(1:18, :), y(1:18), options);
[model2, ~] = psogmbp.fit(X(1:18, :), y(1:18), options);
prediction1 = psogmbp.predict(model1, X(19:end, :));
prediction2 = psogmbp.predict(model2, X(19:end, :));

verifyEqual(testCase, prediction1{:, :}, prediction2{:, :}, 'AbsTol', 1e-12)
end

function testInvalidInputs(testCase)
X = ones(10, 2);
y = (1:10)';
verifyError(testCase, @() psogmbp.fit(X(1:end-1, :), y), 'psogmbp:InvalidInput')
y(4) = NaN;
verifyError(testCase, @() psogmbp.fit(X, y), 'psogmbp:InvalidInput')
y = (1:10)';
y(4) = 0;
verifyError(testCase, @() psogmbp.fit(X, y), 'psogmbp:InvalidInput')
end

function options = fastOptions
options = struct( ...
    'Seed', 7, ...
    'HiddenSize', 3, ...
    'SwarmSize', 6, ...
    'MaxIterations', 5, ...
    'Epochs', 40, ...
    'MaxFail', 3);
end
