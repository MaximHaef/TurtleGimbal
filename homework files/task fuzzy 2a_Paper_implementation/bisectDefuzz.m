function y = bisectDefuzz(x, ymf)
% Bisector of area, same logic as defuzzy.m option 2 (no dependency)
    x   = x(:);
    ymf = ymf(:);
    total = sum(ymf);
    if total == 0
        y = mean(x);              % empty set: take the middle of the range
        return
    end
    cs = cumsum(ymf);
    k  = find(cs > total/2, 1, 'first');
    if k == 1
        y = x(1);                 % guard: defuzzy.m would read x(0) here
    else
        y = (x(k) + x(k-1))/2;
    end
end