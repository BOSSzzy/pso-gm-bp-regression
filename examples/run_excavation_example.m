%% PSO-GM-BP excavation monitoring example
root = fileparts(fileparts(mfilename('fullpath')));
addpath(root)

data = readtable(fullfile(root, 'data', 'excavation_monitoring.csv'));
trainRows = 1:45;
testRows = 46:height(data);
features = {'stress_1', 'stress_2', 'water_settlement'};

[model, info] = psogmbp.fit(data{trainRows, features}, data.target(trainRows));
result = psogmbp.predict(model, data{testRows, features});
actual = data.target(testRows);
errorValues = result.Prediction - actual;
scores = table( ...
    sqrt(mean(errorValues .^ 2)), ...
    mean(abs(errorValues)), ...
    1 - sum(errorValues .^ 2) / sum((actual - mean(actual)) .^ 2), ...
    100 * mean(abs(errorValues ./ actual)), ...
    info.BestLambda, ...
    'VariableNames', {'RMSE', 'MAE', 'R2', 'MAPEPercent', 'BestLambda'});
disp(scores)

figure('Name', 'PSO-GM-BP Example');
tiledlayout(2, 1)
nexttile
plot(data.step(testRows), actual, 'ko-', 'LineWidth', 1.2)
hold on
plot(data.step(testRows), result.Prediction, 'bs-', 'LineWidth', 1.2)
legend('Actual', 'Prediction', 'Location', 'best')
xlabel('Step')
ylabel('Target')
title('Held-out prediction')
grid on

nexttile
plot(data.step(testRows), result.Trend, 'r-', 'LineWidth', 1.2)
hold on
plot(data.step(testRows), result.Residual, 'b-', 'LineWidth', 1.2)
legend('PSO-GM trend', 'PSO-BP residual', 'Location', 'best')
xlabel('Step')
ylabel('Component value')
title('Prediction components')
grid on
