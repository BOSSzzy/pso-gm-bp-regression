function values = gmSequence(gm, count)
%GMSEQUENCE Reconstruct and forecast the original GM(1,1) sequence.

steps = (0:count - 1)';
if abs(gm.a) < 1e-12
    accumulated = gm.FirstValue + gm.b * steps;
else
    accumulated = (gm.FirstValue - gm.b / gm.a) .* exp(-gm.a * steps) + ...
        gm.b / gm.a;
end
values = [gm.FirstValue; diff(accumulated)];
if any(~isfinite(values))
    error('psogmbp:NumericalFailure', 'GM(1,1) generated non-finite values.');
end
end
