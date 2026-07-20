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
trainingRows = info.TrainingRows;
trainingActual = data.target(trainingRows);
scores = table( ...
    sqrt(mean(errorValues .^ 2)), ...
    mean(abs(errorValues)), ...
    1 - sum(errorValues .^ 2) / sum((actual - mean(actual)) .^ 2), ...
    100 * mean(abs(errorValues ./ actual)), ...
    info.BestLambda, ...
    'VariableNames', {'RMSE', 'MAE', 'R2', 'MAPEPercent', 'BestLambda'});
disp(scores)

outputDirectory = fullfile(root, 'results');
if ~isfolder(outputDirectory)
    mkdir(outputDirectory)
end

renderPanels(outputDirectory, data.step(trainingRows), trainingActual, ...
    info.TrainingResult.Prediction, actual, result.Prediction, ...
    'Value', 'Training error', 'Prediction error', 'pso_gm_bp_example.png')

trainingChangeRows = trainingRows(2:end);
trainingChangeActual = diff(trainingActual);
trainingChangePrediction = diff(info.TrainingResult.Prediction);
predictionChangeActual = diff([trainingActual(end); actual]);
predictionChangePrediction = diff([info.TrainingResult.Prediction(end); result.Prediction]);
renderPanels(outputDirectory, data.step(trainingChangeRows), trainingChangeActual, ...
    trainingChangePrediction, predictionChangeActual, predictionChangePrediction, ...
    'Single-step change', 'Training change error', 'Prediction change error', ...
    'pso_gm_bp_changes.png')

function renderPanels(outputDirectory, trainingIndex, trainingActual, ...
        trainingPrediction, predictionActual, prediction, valueLabel, ...
        trainingErrorLabel, predictionErrorLabel, fileName)
figureHandle = figure('Name', fileName, 'Color', 'w', ...
    'Position', [100, 100, 1100, 450]);
layout = tiledlayout(2, 5, 'TileSpacing', 'compact', 'Padding', 'compact');

trainingAxes = nexttile(layout, 1, [1, 4]);
plot(trainingIndex, trainingActual, '-o', 'Color', [0.96, 0.45, 0.42], ...
    'MarkerFaceColor', [0.96, 0.45, 0.42], 'MarkerSize', 4, 'LineWidth', 1.0)
hold on
plot(trainingIndex, trainingPrediction, '--o', 'Color', [0.1, 0.1, 0.1], ...
    'MarkerFaceColor', 'w', 'MarkerSize', 4, 'LineWidth', 1.0)
title('Training model')
ylabel(valueLabel)
legend('Actual', 'Prediction', 'Location', 'best', 'Box', 'off')
box off

predictionIndex = 1:numel(predictionActual);
predictionAxes = nexttile(layout, 5);
plot(predictionIndex, predictionActual, '--o', 'Color', [0.1, 0.1, 0.1], ...
    'MarkerFaceColor', 'w', 'MarkerSize', 4, 'LineWidth', 1.0)
hold on
plot(predictionIndex, prediction, '--^', 'Color', [0.16, 0.47, 0.74], ...
    'MarkerFaceColor', 'w', 'MarkerSize', 4, 'LineWidth', 1.0)
title('Prediction model')
ylabel(valueLabel)
box off

trainingErrorAxes = nexttile(layout, 6, [1, 4]);
bar(trainingIndex, trainingPrediction - trainingActual, 0.55, ...
    'FaceColor', [0.96, 0.45, 0.42], 'EdgeColor', 'none')
yline(0, 'k-', 'LineWidth', 0.7)
xlabel('Training sample index')
ylabel(trainingErrorLabel)
box off

predictionErrorAxes = nexttile(layout, 10);
bar(predictionIndex, prediction - predictionActual, 0.55, ...
    'FaceColor', [0.16, 0.47, 0.74], 'EdgeColor', 'none')
yline(0, 'k-', 'LineWidth', 0.7)
xlabel('Prediction sample index')
ylabel(predictionErrorLabel)
box off

linkaxes([trainingAxes, predictionAxes], 'y')
linkaxes([trainingErrorAxes, predictionErrorAxes], 'y')
exportgraphics(figureHandle, fullfile(outputDirectory, fileName), 'Resolution', 300)
end
