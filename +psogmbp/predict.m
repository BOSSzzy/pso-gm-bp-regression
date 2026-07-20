function result = predict(model, XFuture)
%PREDICT Forecast contiguous future rows using a fitted PSO-GM-BP model.

required = {'Version', 'FeatureCount', 'TrainingLength', 'GM', ...
    'InputSettings', 'ResidualSettings', 'Network'};
if ~isstruct(model) || ~isscalar(model) || ...
        ~all(isfield(model, required))
    error('psogmbp:InvalidModel', 'model is not a fitted PSO-GM-BP model.');
end
if ~isnumeric(XFuture) || ~isreal(XFuture) || ~ismatrix(XFuture) || ...
        any(~isfinite(XFuture(:))) || size(XFuture, 2) ~= model.FeatureCount
    error('psogmbp:InvalidInput', ...
        'XFuture must be a finite real matrix with %d columns.', model.FeatureCount);
end

horizon = size(XFuture, 1);
if horizon == 0
    result = table(zeros(0, 1), zeros(0, 1), zeros(0, 1), ...
        'VariableNames', {'Trend', 'Residual', 'Prediction'});
    return
end

sequence = gmSequence(model.GM, model.GM.SampleCount + horizon);
trend = sequence(model.GM.SampleCount + 1:end);
normalizedX = mapminmax('apply', XFuture', model.InputSettings);
normalizedResidual = model.Network(normalizedX);
residual = mapminmax('reverse', normalizedResidual, model.ResidualSettings)';
prediction = trend + residual;
if any(~isfinite(prediction))
    error('psogmbp:NumericalFailure', 'The fitted model produced non-finite predictions.');
end
result = table(trend, residual, prediction, ...
    'VariableNames', {'Trend', 'Residual', 'Prediction'});
end
